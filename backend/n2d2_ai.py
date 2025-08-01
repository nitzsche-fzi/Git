# Copyright (C) 2022-2025 FZI Forschungszentrum Informatik, Karlsruhe, Germany
# Licensed under the EUPL, Version 1.2
# Contact:  Sven Nitzsche (nitzsche@fzi.de)

from typing import NamedTuple, Tuple
import torch
from norse.torch.functional.threshold import threshold
from norse.torch.module.snn import SNN, SNNCell, SNNRecurrent, SNNRecurrentCell

"""
Python implenmentation of the N2D2_ai model. The term du_u, which acts like a decay constant for the second
potential u, enables this model to reproduce more firing patterns than an N2D2 neuron, such as Integrator.
"""


class N2D2aiParameters(NamedTuple):
    """Parametrization of N2D2ai model.

    Default parameters. v is x_1 and u is x_2.

    Parameters:
        dv_v (torch.Tensor): coefficient of v(t) in v(t+1) in the Euler integration step
        dv_iu (torch.Tensor): coefficient of i(t) * u(t) in v(t+1) in the Euler integration step
        dv_usq (torch.Tensor): coefficient of u(t)^2 in v(t+1) in the Euler integration step
        du_u (torch.Tensor): coefficient of u(t) in u(t+1) in the Euler integration step
        du_isq (torch.Tensor): coefficient of i(t)^2 in u(t+1) in the Euler integration step
        v_th (torch.Tensor): threshold potential
        v_i (torch.Tensor): coefficient of i(t) in v(t+1) in the threshold equations
        v_u (torch.Tensor): coefficient of u(t) in v(t+1) in the threshold equations
        u_i (torch.Tensor): coefficient of i(t) in u(t+1) in the threshold equations
        u_u (torch.Tensor): coefficient of u(t) in u(t+1) in the threshold equations
        method (str): method to determine the spike threshold
                      (relevant for surrogate gradients)
        alpha (float): hyper parameter to use in surrogate gradient computation
    """

    dv_v: torch.Tensor = torch.as_tensor(-1)
    dv_iu: torch.Tensor = torch.as_tensor(-1)
    dv_usq: torch.Tensor = torch.as_tensor(0.1)
    du_u: torch.Tensor = torch.as_tensor(0)
    du_isq: torch.Tensor = torch.as_tensor(-0.5)
    v_th: torch.Tensor = torch.as_tensor(8.2)
    v_i: torch.Tensor = torch.as_tensor(-0.64)
    v_u: torch.Tensor = torch.as_tensor(0.017)
    u_i: torch.Tensor = torch.as_tensor(0.58)
    u_u: torch.Tensor = torch.as_tensor(0.72)
    method: str = 'super'
    alpha: float = torch.as_tensor(100.0)


class N2D2aiState(NamedTuple):
    """State of an N2D2ai neuron.

    Parameters:
        v (torch.Tensor): membrane potential (x_1)
        u (torch.Tensor): second potential (x_2)
    """

    z: torch.Tensor
    v: torch.Tensor
    u: torch.Tensor


class N2D2aiFeedForwardState(NamedTuple):
    """State of an N2D2ai neuron.

    Parameters:
        v (torch.Tensor): membrane potential (x_1)
        u (torch.Tensor): second potential (x_2)
    """

    v: torch.Tensor
    u: torch.Tensor


def n2d2ai_step(
    input_spikes: torch.Tensor,
    state: N2D2aiState,
    input_weights: torch.Tensor,
    recurrent_weights: torch.Tensor,
    p: N2D2aiParameters = N2D2aiParameters(),
    dt: float = 1,
) -> Tuple[torch.Tensor, N2D2aiState]:
    r"""Computes a single euler-integration step of an N2D2ai neuron-model.
    More specifically it implements one integration step of the following ODE

    .. math::
        \begin{align*}
            \dot{v} &= dv_v v + dv_iu i u + dv_usq u^2\\
            \dot{u} &= du_u u + du_isq * i^2
        \end{align*}

    together with the jump condition

    .. math::
        z = \Theta(v - v_{\text{th}})

    and transition equations

    .. math::
        \begin{align*}
            v &= (1-z) v + z (v_i i + v_u u) \\
            u &= (1-z) u + z (u_i i + u_u u)
        \end{align*}

    Parameters:
        input_spikes (torch.Tensor): the input spikes at the current time step
        state (N2D2State): current state of the N2D2 neuron
        input_weights (torch.Tensor): synaptic weights for incoming spikes
        recurrent_weights (torch.Tensor): synaptic weights for recurrent spikes
        p (N2D2Parameters): parameters of an N2D2 neuron
        dt (float): integration timestep to use
    """

    # compute current jumps
    i_jump = torch.nn.functional.linear(input_spikes, input_weights) +\
        torch.nn.functional.linear(state.z, recurrent_weights)

    # compute v, u updates for no spike
    dv = p.dv_v * state.v + p.dv_iu * i_jump * state.u + p.dv_usq * state.u**2
    v_decayed = state.v + dt * dv
    du = p.du_u * state.u + p.du_isq * i_jump**2
    u_decayed = state.u + dt * du

    # compute v, u updates after spike
    v_reset = p.v_i * i_jump + p.v_u * state.u
    u_reset = p.u_i * i_jump + p.u_u * state.u

    # compute new spike
    z_new = threshold(v_decayed - p.v_th, p.method, p.alpha)

    # compute v, u updates
    v_new = (1 - z_new) * v_decayed + z_new * v_reset
    u_new = (1 - z_new) * u_decayed + z_new * u_reset

    return z_new, N2D2aiState(z_new, v_new, u_new)


def n2d2ai_feed_forward_step(
    input_spikes: torch.Tensor,
    state: N2D2aiFeedForwardState,
    p: N2D2aiParameters = N2D2aiParameters(),
    dt: float = 1,
) -> Tuple[torch.Tensor, N2D2aiFeedForwardState]:
    r"""Computes a single euler-integration step of an N2D2ai neuron-model.
    It takes as input the input current as generated by an arbitrary torch
    module or function. More specifically it implements one integration step
    of the following ODE

    .. math::
        \begin{align*}
            \dot{v} &= dv_v v + dv_iu i u + dv_usq u^2\\
            \dot{u} &= du_u u + du_isq * i^2
        \end{align*}

    together with the jump condition

    .. math::
        z = \Theta(v - v_{\text{th}})

    and transition equations

    .. math::
        \begin{align*}
            v &= (1-z) v + z (v_i i + v_u u) \\
            u &= (1-z) u + z (u_i i + u_u u)
        \end{align*}

    Parameters:
        input_spikes (torch.Tensor): the input spikes at the current time step
        state (N2D2State): current state of the N2D2 neuron
        p (N2D2Parameters): parameters of an N2D2 neuron
        dt (float): integration timestep to use
    """
    # compute v, u updates for no spike
    dv = p.dv_v * state.v + p.dv_iu * input_spikes * state.u + p.dv_usq * state.u**2
    v_decayed = state.v + dt * dv
    du = p.du_u * state.u + p.du_isq * input_spikes**2
    u_decayed = state.u + dt * du

    # compute v, u updates after spike
    v_reset = p.v_i * input_spikes + p.v_u * state.u
    u_reset = p.u_i * input_spikes + p.u_u * state.u

    # compute new spike
    z_new = threshold(v_decayed - p.v_th, p.method, p.alpha)

    # compute v, u updates
    v_new = (1 - z_new) * v_decayed + z_new * v_reset
    u_new = (1 - z_new) * u_decayed + z_new * u_reset

    return z_new, N2D2aiFeedForwardState(v_new, u_new)


class N2D2aiCell(SNNCell):
    r"""Computes a single euler-integration step of an N2D2ai neuron-model *without* recurrence.
    It takes as input the input current as generated by an arbitrary torch
    module or function. More specifically it implements one integration step
    of the following ODE

    .. math::
        \begin{align*}
            \dot{v} &= dv_v v + dv_iu i u + dv_usq u^2\\
            \dot{u} &= du_u u + du_isq * i^2
        \end{align*}

    together with the jump condition

    .. math::
        z = \Theta(v - v_{\text{th}})

    and transition equations

    .. math::
        \begin{align*}
            v &= (1-z) v + z (v_i i + v_u u) \\
            u &= (1-z) u + z (u_i i + u_u u)
        \end{align*}

    Parameters:
        p (N2D2Parameters): parameters of an N2D2 neuron
    """

    def __init__(self, p: N2D2aiParameters = N2D2aiParameters(), **kwargs):
        super().__init__(
            n2d2ai_feed_forward_step,
            self.initial_state,
            p=p,
            **kwargs,
        )

    def initial_state(self, input_tensor: torch.Tensor) -> N2D2aiFeedForwardState:
        state = N2D2aiFeedForwardState(
            v=torch.zeros(
                *input_tensor.shape,
                device=input_tensor.device,
                dtype=input_tensor.dtype,
            ),
            u=torch.zeros(
                *input_tensor.shape,
                device=input_tensor.device,
                dtype=input_tensor.dtype,
            ),
        )
        state.v.requires_grad = True
        state.u.requires_grad = True
        return state


class N2D2aiRecurentCell(SNNRecurrentCell):
    r"""Computes a single euler-integration step of an N2D2ai neuron-model *with* recurrence.
    It takes as input the input current as generated by an arbitrary torch
    module or function. More specifically it implements one integration step
    of the following ODE

    .. math::
        \begin{align*}
            \dot{v} &= dv_v v + dv_iu i u + dv_usq u^2\\
            \dot{u} &= du_u u + du_isq * i^2
        \end{align*}

    together with the jump condition

    .. math::
        z = \Theta(v - v_{\text{th}})

    and transition equations

    .. math::
        \begin{align*}
            v &= (1-z) v + z (v_i i + v_u u) \\
            u &= (1-z) u + z (u_i i + u_u u)
        \end{align*}

    Parameters:
        p (N2D2Parameters): parameters of an N2D2 neuron
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        p: N2D2aiParameters = N2D2aiParameters(),
        **kwargs,
    ):
        super().__init__(
            activation=n2d2ai_step,
            state_fallback=self.initial_state,
            p=p,
            input_size=input_size,
            hidden_size=hidden_size,
            **kwargs,
        )

    def initial_state(self, input_tensor: torch.Tensor) -> N2D2aiState:
        dims = (*input_tensor.shape[:-1], self.hidden_size)
        state = N2D2aiState(
            z=torch.zeros(
                *dims,
                device=input_tensor.device,
                dtype=input_tensor.dtype,
            ),
            v=torch.zeros(
                *dims,
                device=input_tensor.device,
                dtype=input_tensor.dtype,
            ),
            u=torch.zeros(
                *dims,
                device=input_tensor.device,
                dtype=input_tensor.dtype,
            ),
        )
        state.v.requires_grad = True
        state.u.requires_grad = True
        return state


class N2D2ai(SNN):

    def __init__(self, p: N2D2aiParameters = N2D2aiParameters(), **kwargs):
        super().__init__(
            activation=n2d2ai_feed_forward_step,
            state_fallback=self.initial_state,
            p=p,
            **kwargs,
        )

    def initial_state(self, input_tensor: torch.Tensor) -> N2D2aiFeedForwardState:
        state = N2D2aiFeedForwardState(
            v=torch.zeros(
                input_tensor.shape[1:],  # Assume first dimension is time
                device=input_tensor.device,
                dtype=input_tensor.dtype,
            ),
            u=torch.zeros(
                input_tensor.shape[1:],  # Assume first dimension is time
                device=input_tensor.device,
                dtype=input_tensor.dtype,
            ),
        )
        state.v.requires_grad = True
        state.u.requires_grad = True
        return state


class N2D2aiRecurrent(SNNRecurrent):

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        p: N2D2aiParameters = N2D2aiParameters(),
        **kwargs,
    ):
        super().__init__(
            activation=n2d2ai_step,
            state_fallback=self.initial_state,
            input_size=input_size,
            hidden_size=hidden_size,
            p=p,
            **kwargs,
        )

    def initial_state(self, input_tensor: torch.Tensor) -> N2D2aiState:
        dims = (  # Remove first dimension (time)
            *input_tensor.shape[1:-1],
            self.hidden_size,
        )
        state = N2D2aiState(
            z=torch.zeros(
                *dims,
                device=input_tensor.device,
                dtype=input_tensor.dtype,
            ),
            v=torch.zeros(
                *dims,
                device=input_tensor.device,
                dtype=input_tensor.dtype,
            ),
            u=torch.zeros(
                *dims,
                device=input_tensor.device,
                dtype=input_tensor.dtype,
            ),
        )
        state.v.requires_grad = True
        state.u.requires_grad = True
        return state
