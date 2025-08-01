# Copyright (C) 2022-2025 FZI Forschungszentrum Informatik, Karlsruhe, Germany
# Licensed under the EUPL, Version 1.2
# Contact:  Sven Nitzsche (nitzsche@fzi.de)

import re
import os
from warnings import warn
import inspect
from functools import wraps
from typing import Union

import torch
from pandas import DataFrame
import numpy as np
from math import ceil

import matplotlib.pyplot as plt
import ipywidgets as w
from IPython.display import display

from norse.torch.functional.izhikevich import (
    IzhikevichParameters,
    IzhikevichSpikingBehavior,
    IzhikevichState,
)
from norse.torch.module.lif_adex import (
    LIFAdExParameters,
    LIFAdExCell
)
from norse.torch import (
    LIFCell, LIFRecurrentCell, LIFParameters,
    LICell, IzhikevichCell
)
from backend.n2d2_ai import (
    N2D2aiParameters, N2D2aiCell
)

# plt.ioff()


def get_function_arguments(func, *args, **kwargs):
    '''
    Function that returns a dictionary with all parameters of a function it receives as input.

    Arguments:
        func: function to be evaluated
        *args, **kwargs: arguments you would pass this function

    Returns:
        arguments_dict: dictionary of all function arguments names and their values.
    '''

    signature = inspect.signature(func)
    bound_arguments = signature.bind(*args, **kwargs)
    bound_arguments.apply_defaults()
    arguments_dict = dict(bound_arguments.arguments)

    return arguments_dict


# UI

def neuron_model_UI(function_label):
    '''
    Decorator for functions of plot_neuron_model type, for interactive plotting.

    Arguments: ranges default values, saving_directory, log_file_path
        parameters...
    '''

    def decorate(neuron_model):
        '''
        Inner function for generating the UI.
        '''

        @wraps(neuron_model)
        def wrapper(*args, **kwargs):

            # Saving directory - later: dir_name and log_file_path as arguments
            current_dir = os.path.dirname(os.path.abspath(__file__))
            parent_dir = os.path.dirname(current_dir)
            dir_name = os.path.join(parent_dir, 'neuron_dynamics')
            dir_name = os.path.join(dir_name, function_label)
            print(dir_name)
            log_file = function_label + r' log.csv'
            if not os.path.exists(dir_name):
                os.makedirs(dir_name)
            os.chdir(dir_name)

            # Interactive display layout
            box_layout = w.Layout(border='solid 1px black', margin='0px 10px 10px 0px', padding='5px 5px 5px 5px')

            # Widgets for the input spikes
            input_spikes_arguments = get_function_arguments(evaluate_ui_input_spikes, *args, **kwargs)
            widgets_input_spikes = [w.Label('Input spikes parameters')]
            delete_keys = ''
            for key in input_spikes_arguments.keys():
                if key=='time_steps':
                    input_spikes_arguments[key] = w.IntText(value=input_spikes_arguments[key], step=10, description=key, tooltip=key)
                elif input_spikes_arguments[key]=={}:
                    delete_keys = key
                    continue
                else:
                    input_spikes_arguments[key] = w.Text(value=str(input_spikes_arguments[key]), continuous_update=False, description=key, tooltip=key)
                widgets_input_spikes.append(input_spikes_arguments[key])
            if delete_keys!='':
                del input_spikes_arguments[delete_keys]
            if 'input_type' in input_spikes_arguments.keys():
                input_spikes_arguments['input_type'].tooltip = 'constant, linear, custom or tuple of these strings'

            # input_type = w.Text(value='constant', description='Input type:', continuous_update=False,
            #                     tooltip='constant, linear, custom or tuple of these strings')
            # start_timestep = w.Text(value='20', description='Start timesteps:', continuous_update=False, tooltip='Start timesteps')
            # stop_timestep = w.Text(value='50', description='Stop timesteps:', continuous_update=False, tooltip='Stop timesteps')
            # height_spike = w.Text(value='1', description='Spike heights:', continuous_update=False, tooltip='Spike heights')

            box_input_param = w.VBox(widgets_input_spikes)
            box_input_param.layout = box_layout

            # Widget for relevant y interval:
            y_potential_bottom = w.FloatText(value=None, description='y_potential_min', tooltip='Bottom y value where to crop the graph')
            y_potential_top = w.FloatText(value=None, description='y_potential_max', tooltip='Top y value where to crop the graph')
            y_potential_checkbox = w.Checkbox(value=False, description='Apply y on potential', indent=False)
            box_y_potential = w.VBox([w.Label('Potential y interval:'), y_potential_bottom, y_potential_top, y_potential_checkbox])
            box_y_potential.layout = box_layout

            y_discharge_bottom = w.FloatText(value=None, description='y_discharge_min', tooltip='Bottom y value where to crop the graph')
            y_discharge_top = w.FloatText(value=None, description='y_discharge_max', tooltip='Top y value where to crop the graph')
            y_discharge_checkbox = w.Checkbox(value=False, description='Apply y on discharge', indent=False)
            box_y_discharge = w.VBox([w.Label('Discharge y interval:'), y_discharge_bottom, y_discharge_top, y_discharge_checkbox])
            box_y_discharge.layout = box_layout

            update_plot_button = w.Button(description='Update input', button_style='success',
                                                tooltip='CLICK to update the input parameters.')
            box_manual_update = w.VBox([box_input_param, box_y_potential, box_y_discharge, update_plot_button])
            box_manual_update.layout = box_layout

            # Widgets for the neuron model arguments - later: default values predefined, ranges as arguments
            neuron_model_arguments = get_function_arguments(neuron_model, *args, **kwargs)
            neuron_model_arguments.pop('input_data', None)
            widgets_neuron_models = [w.Label('Function parameters')]
            delete_keys = ''
            for key in neuron_model_arguments.keys():
                if key=='quantize':
                    neuron_model_arguments[key] = w.Checkbox(value=neuron_model_arguments[key], description="Quantize parameters", tooltip='Quantize parameters')
                elif key=='log_2_e_fast':
                    neuron_model_arguments[key] = w.Checkbox(value=neuron_model_arguments[key], description="log_2_e_fast", tooltip='log_2_e_fast?')
                elif key=='exp_method':
                    neuron_model_arguments[key] = w.Dropdown(options=['exact', 'interpolation_torch', 'interpolation_bit_shifts',
                                                                      'cordic_v1', 'cordic_v2'],
                                                             value='exact', description='Exp implementation:', disabled=False)
                elif key in {'dt_ms', 'wl_voltage', 'fl_voltage', 'wl_current', 'fl_current', 'cordic_steps'}:
                    neuron_model_arguments[key] = w.IntText(value=neuron_model_arguments[key], step=1, description=key, tooltip=key)
                elif key=='kwargs':
                    delete_keys = key
                    continue
                else:
                    neuron_model_arguments[key] = w.FloatText(value=neuron_model_arguments[key],
                                                                step=np.abs(neuron_model_arguments[key])/10,
                                                                description=key, tooltip=key)
                widgets_neuron_models.append(neuron_model_arguments[key])
            if delete_keys!='':
                del neuron_model_arguments[delete_keys]

            box_function_param = w.VBox(widgets_neuron_models)
            box_function_param.layout = box_layout

            # Widgets to save figure and log
            save_file = w.Text(value='', placeholder='File name here, without extension')
            save_button = w.Button(description='Save to file', button_style='success',
                                tooltip='CLICK to save figure in .png and .svg formats.\nDestination folder:\n' + dir_name)

            box_save = w.VBox([save_file, save_button])
            box_save.layout = box_layout

            # UI control
            ui = w.VBox([box_manual_update, box_function_param, box_save])

            # Total function that incorporates both generate_input_spikes and plot_neuron_model:
            def plot_potential(**kwargs):

                plt.close()
                l = {key: input_spikes_arguments[key].value for key in input_spikes_arguments.keys()}
                input_spikes = evaluate_ui_input_spikes(**l)
                fig, *values = plot_neuron_model_potential(function_label)(neuron_model)(input_data=input_spikes, **kwargs)

                if y_potential_checkbox.value==True:
                    fig.axes[0].set_ylim(bottom=y_potential_bottom.value, top=y_potential_top.value)

                return fig

            def plot_discharge(**kwargs):

                plt.close()
                l = {key: input_spikes_arguments[key].value for key in input_spikes_arguments.keys()}
                input_spikes = evaluate_ui_input_spikes(**l)
                fig, *values = plot_neuron_model_discharge()(neuron_model)(input_data=input_spikes, **kwargs)

                if y_discharge_checkbox.value==True:
                    fig.axes[0].set_ylim(bottom=y_discharge_bottom.value, top=y_discharge_top.value)

                return fig

            # Create interactive plot
            out = w.Output()
            with out:
                output_potential = w.interactive_output(plot_potential, neuron_model_arguments)
                output_discharge = w.interactive_output(plot_discharge, neuron_model_arguments)
                plot_box = w.VBox([output_potential, output_discharge])
                display(plot_box)
            final_display = w.HBox([ui, out])
            display(final_display)

            # Customize button functions
            # Save button
            def clicked_save_button(button):

                temp_dict = {key: input_spikes_arguments[key].value for key in input_spikes_arguments.keys()}
                input_spikes = evaluate_ui_input_spikes(**temp_dict)
                kwargs = {key: neuron_model_arguments[key].value for key in neuron_model_arguments.keys()}
                plot_file_name = save_file.value
                logger(log_file, plot_file_name, **kwargs)

                fig, *values = plot_neuron_model_potential(function_label)(neuron_model)(input_data=input_spikes, **kwargs)
                if y_potential_checkbox.value==True:
                    fig.axes[0].set_ylim(bottom=y_potential_bottom.value, top=y_potential_top.value)
                plt.savefig(plot_file_name + r'_potential.png')
                plt.savefig(plot_file_name + r'_potential.svg')
                plt.close()

                fig, *values = plot_neuron_model_discharge()(neuron_model)(input_data=input_spikes, **kwargs)
                if y_discharge_checkbox.value==True:
                    fig.axes[0].set_ylim(bottom=y_discharge_bottom.value, top=y_discharge_top.value)
                plt.savefig(plot_file_name + r'_discharge.png')
                plt.savefig(plot_file_name + r'_discharge.svg')
                plt.close()

                return
            save_button.on_click(clicked_save_button)

            def manual_update(button):
                with out:
                    out.clear_output()
                    output_potential = w.interactive_output(plot_potential, neuron_model_arguments)
                    output_discharge = w.interactive_output(plot_discharge, neuron_model_arguments)
                    plot_box = w.VBox([output_potential, output_discharge])
                    display(plot_box)
                return
            update_plot_button.on_click(manual_update)

        return wrapper
    return decorate


# Standardized logger

def logger(file_path, plot_name, comments='', **kwargs):
    '''
    General logger function. The format of kwargs is the same as the attributes of the neuron_model
    functions. This function writes the arguments in kwargs to a csv file at file_path, along with
    the name of the corresponding plot plot_name.
    '''

    # Remove the input_data entry in case it exists - we only log the parameters
    kwargs.pop('input_data', None)

    # Open the file in append & read mode ('a+')
    with open(file_path, "a+") as file_object:
        # If file is empty, append header line
        file_object.seek(0)
        data = file_object.read(100)
        if len(data) > 0:
            file_object.write("\n")
        else:
            # Header
            line = r'Plot name' + ', '
            for key in kwargs.keys():
                line += key + ', '
            line += 'comments'
            file_object.write(line)
            file_object.write('\n')
        # Append parameters
        line = plot_name + ', '
        for val in kwargs.values():
            line += str(val) + ', '
        line += comments
        file_object.write(line)

    return


def get_row_as_dict(dataframe: DataFrame, plot_name: str):
    """
    Initializes the parameters of a neuron model with the values from a DataFrame
    generated from a standard log file.
    Returns a dictionary of all columns in the row where the 'Plot name' column matches the given string,
    excluding the 'Plot name' key.

    Parameters:
        dataframe (pd.DataFrame): The pandas dataframe containing the data.
        plot_name (str): The value to search for in the 'Plot name' column.

    Returns:
        dict: A dictionary of the row's data without the 'Plot name' key, or an empty dict if no match is found.
    """

    row = dataframe[dataframe['Plot name'] == plot_name]

    if not row.empty:
        result_dict = row.iloc[0].to_dict()
        result_dict.pop('Plot name', None)  # Remove 'Plot name' key
        return result_dict
    else:
        return {}


# Generate input

def evaluate_ui_input_spikes(time_steps=100, input_type=r"('constant',)", start_timestep=r'(0,)',
                             stop_timestep=r'(100,)', height_spike=r'(1,)', **kwargs):
    '''
    Function that translates inputs of the type coming from ui_input to correct inputs for the generate_input_spikes function.
     - time_steps: int
     - input_type: string to tuple with re.split
     - start_timestep, stop_timestep, height_spike: string to tuple with eval
    '''

    input_type = eval(input_type)
    start_timestep = eval(start_timestep)
    stop_timestep = eval(stop_timestep)
    height_spike = eval(height_spike)

    return generate_input_spikes(time_steps, input_type, start_timestep, stop_timestep, height_spike)


def generate_single_input(time_steps: int, input_type: str, start_timestep: Union[int, tuple], stop_timestep: int, height_spike: Union[float, tuple]) -> np.ndarray:
    '''
    Funtion internally called in generate_input_spikes, after dealing with the listed input.
    This function generates the data of a single input and gives it back to generate_input_spikes,
    to add it to other possible entries.

    Arguments: as in generate_input_spikes, but all int / string / float

    Returns: np.array
    '''

    data = np.zeros([time_steps, 1])

    if input_type=='constant' or input_type=="'constant'":
        spike_timesteps = [spike for spike in range(start_timestep, min(stop_timestep, time_steps))]
        np.put(data, spike_timesteps, height_spike)
    elif input_type=='linear' or input_type=="'linear'":
        spike_timesteps = [spike for spike in range(start_timestep, min(stop_timestep, time_steps))]
        # Use the correct step size also for the case when stop_timesteps > time_steps
        spike_heights = np.linspace(0, height_spike, num = stop_timestep - start_timestep)[:len(spike_timesteps)]
        np.put(data, spike_timesteps, spike_heights)
    elif input_type=='custom' or input_type=="'custom'":
        if type(start_timestep)==int:
            if start_timestep<time_steps:
                spike_timesteps = [start_timestep]
            else:
                spike_timesteps = []
        else:
            spike_timesteps = [spike for spike in start_timestep if spike < time_steps]
        if type(height_spike)==tuple:
            if len(height_spike)==len(start_timestep):
                np.put(data, spike_timesteps, height_spike[:len(spike_timesteps)])
            else:
                np.put(data, spike_timesteps, height_spike[0])
        else:
            np.put(data, spike_timesteps, height_spike)
    else:
        warn('You passed the input_type variable an unknown identifier. Input ignored.\nValid strings: constant, linear or custom. Your input: ' + input_type)

    return data


def generate_input_spikes(time_steps=100, input_type=('constant',), start_timestep=(0,), stop_timestep=(100,), height_spike=(1,), **kwargs):
    '''
    Function that generates the input spikes and should replace the generate_data and generate_data_izhikevich functions.
    There are three types of input spike patterns that can be generated:
        - constant: every timestep a spike is generated; all spikes have the same height;
        - linear: every timestep a spike is generated; spike height linearly increases from 0;
        - custom: spikes of constant height are generated at custom timesteps.
    This function takes as inputs both single values and tuples.
    If there is a single value in either height_spike or input_spike, the first entry of each array will be
    taken for all ranges.

    Arguments:
        time_steps: int
            total number of time steps (starts from 0);
        input_type: tuple of strings
            type of the input spike pattern to be generated;
        start_timestep: tuple of ints
            timestep of the first spike in pattern; for input_type=='custom': all timesteps where spikes exist;
        stop_timestep: tuple of ints
            timestep of the last spike in pattern; for input_type=='custom': not used;
        height_spike: tuple of floats
            height of the spikes for input_type=='linear': heights start at 0 and linearly increase to this maximum value

    Returns:
        data: np.array
    '''

    data = np.zeros([time_steps, 1])
    # Check for input type, single or multiple instructions
    if type(input_type)==str or len(input_type)==1:
        if len(input_type)==1:
            input_type = input_type[0]
        if input_type=='custom' or input_type=="'custom'":
            data = generate_single_input(time_steps, input_type, start_timestep, stop_timestep, height_spike)
        else:
            if type(start_timestep)==int:
                data = generate_single_input(time_steps, input_type, start_timestep, stop_timestep, height_spike)
            else:
                data = np.zeros([time_steps, 1])
                if type(height_spike)==float or type(height_spike)==int:
                    for i in range(len(start_timestep)):
                        data_temp = generate_single_input(time_steps, input_type, start_timestep[i], stop_timestep[i], height_spike)
                        data = data + data_temp
                else:
                    for i in range(len(start_timestep)):
                        data_temp = generate_single_input(time_steps, input_type, start_timestep[i], stop_timestep[i], height_spike[i])
                        data = data + data_temp
    else:
        data = np.zeros([time_steps, 1])
        if type(height_spike)==float or type(height_spike)==int:
            for i in range(len(start_timestep)):
                data_temp = generate_single_input(time_steps, input_type[i], start_timestep[i], stop_timestep[i], height_spike)
                data = data + data_temp
        else:
            for i in range(len(start_timestep)):
                data_temp = generate_single_input(time_steps, input_type[i], start_timestep[i], stop_timestep[i], height_spike[i])
                data = data + data_temp

    return data


# Plot

def plot_neuron_model_potential(function_label):
    '''
    Decorator for functions of neuron_model type, for plotting spikes AND membrane potentials.

    Arguments:
        function_label: str
            for plot labeling
    '''

    def decorate(neuron_model):
        '''
        Inner function for plotting.
        '''

        @wraps(neuron_model)
        def wrapper(*args, **kwargs):

            # Get the data we need for plotting
            spikes, voltages, currents = neuron_model(*args, **kwargs) # For Izhikevich, N2D2: recovery is in currents
            output_spike_idx = np.where(spikes.detach().numpy().reshape(len(spikes)) != 0)[0]
            func_arg_dict = get_function_arguments(neuron_model, *args, **kwargs)
            v_th = func_arg_dict.get('v_th')
            input_data = func_arg_dict.get('input_data')
            input_spike_idx = np.flatnonzero(input_data)
            time_steps = len(input_data)

            # Plot membrane potential and current
            fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(10, 8), height_ratios=[8, 1, 1], sharex=False)
            if function_label=='Izhikevich' or function_label=='N2D2':
                a0.set_ylabel('Membrane potential / Recovery', fontsize=14)
                a0.plot(currents.detach(), c='blue', label=function_label + " recovery")
            else:
                a0.set_ylabel('Membrane potential / Current', fontsize=14)
                a0.plot(currents.detach(), c='blue', label=function_label + " current")
            a0.tick_params(axis='both', which='major', labelsize=14)
            a0.grid(True)
            a0.plot(voltages.detach(), c='red', label=function_label + " voltage")
            if v_th!=None:
                a0.axhline(v_th, color='green', linestyle='--', label='v_th')
            a0.set_xticklabels([])
            a0.set_xlim(left=0, right=time_steps)
            a0.legend(fontsize=14)

            # Plot output spikes
            a1.set_ylabel('Output\nspikes', fontsize=14)
            a1.grid(True)
            a1.set_yticks([0, 1])
            a1.tick_params(axis='both', which='major', labelsize=14)
            a1.set_xticklabels([])
            a1.set_xlim(left=0, right=time_steps)
            a1.set_ylim(bottom=0, top=1)
            if len(output_spike_idx)>0:
                a1.stem(output_spike_idx, [1]*len(output_spike_idx), basefmt=' ', linefmt='tab:orange', markerfmt='D')

            # Plot input spikes and time axis
            a2.set_ylabel('Input\nspikes', fontsize=14)
            a2.set_yticks([0, ceil(np.max(input_data))])
            a2.tick_params(axis='both', which='major', labelsize=14)
            a2.set_xlabel('Time steps', fontsize=14)
            a2.set_xlim(left=0, right=time_steps)
            a2.set_ylim(bottom=-ceil(np.max(abs(input_data))), top=ceil(np.max(abs(input_data))))
            a2.grid(True)
            if len(input_spike_idx)>0:
                a2.stem(input_spike_idx, input_data[input_spike_idx], basefmt=' ', linefmt='cyan', markerfmt='D')

            plt.tight_layout()
            plt.subplots_adjust(wspace=0, hspace=0.1)

            return fig, spikes, voltages, currents
        return wrapper
    return decorate


def plot_neuron_model_discharge():
    '''
    Decorator for functions of neuron_model type, for plotting spike discharge intervals.
    '''

    def decorate(neuron_model):
        '''
        Inner function for plotting.
        '''

        @wraps(neuron_model)
        def wrapper(*args, **kwargs):

            # Get the data we need for plotting
            spikes, voltages, currents = neuron_model(*args, **kwargs) # For Izhikevich: recovery is in currents
            output_spike_idx = np.where(spikes.detach().numpy().reshape(len(spikes)) != 0)[0]
            func_arg_dict = get_function_arguments(neuron_model, *args, **kwargs)
            input_data = func_arg_dict.get('input_data')
            input_spike_idx = np.flatnonzero(input_data)
            time_steps = len(input_data)

            # Calculate discharge intervals
            t_output = []
            t_output_discharge = []
            for i in range(len(output_spike_idx)):
                if len(t_output)==0:
                    t_output.append(output_spike_idx[i])
                    t_output_discharge.append(output_spike_idx[i] - input_spike_idx[0])
                else:
                    t_output.append(output_spike_idx[i])
                    t_output_discharge.append(output_spike_idx[i] - output_spike_idx[i-1])

            # Plot membrane potential and current
            fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(10, 6), height_ratios=[6, 1, 1], sharex=False)
            a0.set_ylabel('Spike discharge intervals', fontsize=14)
            a0.plot(t_output, t_output_discharge, 'xb')
            a0.tick_params(axis='both', which='major', labelsize=14)
            a0.grid(True)
            a0.set_xticklabels([])
            a0.set_xlim(left=0, right=time_steps)

            # Plot output spikes
            a1.set_ylabel('Output\nspikes', fontsize=14)
            a1.grid(True)
            a1.set_yticks([0, 1])
            a1.tick_params(axis='both', which='major', labelsize=14)
            a1.set_xticklabels([])
            a1.set_xlim(left=0, right=time_steps)
            a1.set_ylim(bottom=0, top=1)
            if len(output_spike_idx)>0:
                a1.stem(output_spike_idx, [1]*len(output_spike_idx), basefmt=' ', linefmt='tab:orange', markerfmt='D')

            # Plot input spikes and time axis
            a2.set_ylabel('Input\nspikes', fontsize=14)
            a2.set_yticks([0, ceil(np.max(input_data))])
            a2.tick_params(axis='both', which='major', labelsize=14)
            a2.set_xlabel('Time steps', fontsize=14)
            a2.set_xlim(left=0, right=time_steps)
            a2.set_ylim(bottom=-ceil(np.max(abs(input_data))), top=ceil(np.max(abs(input_data))))
            a2.grid(True)
            if len(input_spike_idx)>0:
                a2.stem(input_spike_idx, input_data[input_spike_idx], basefmt=' ', linefmt='cyan', markerfmt='D')

            plt.tight_layout()
            plt.subplots_adjust(wspace=0, hspace=0.1)

            return fig, spikes, voltages, currents
        return wrapper
    return decorate


# Neuron models

def run_cell(cell, data, izhikevich=False, n2d2=False):

    s = None
    spikes = list()
    voltages = list()
    currents = list()
    for time_step in data:
        z, s = cell(time_step, s)
        spikes.append(z)
        voltages.append(s.v)
        if izhikevich or n2d2: # We have no current, but a recovery voltage
            currents.append(s.u)
        else: # We have an output current
            currents.append(s.i)

    return torch.stack(spikes), torch.stack(voltages), torch.stack(currents)


def lif_neuron_model(input_data=generate_input_spikes(200, 'constant', 20, 200, 1),
                     dt_ms=1, tau_mem_inv=100, tau_syn_inv=200, v_th=1, **kwargs):
    '''
    Function that calculates the Leaky Integrate and Fire neuron model from norse.torch.
    The input order is standardized for all neuron_model functions: dt_ms, time_steps, input_data,
    followed by all actual function parameters.

    Arguments:
        input_data: np.array
            input spike pattern, as generated by generate_input_spikes; len == time_steps
        dt_ms: float
            size of a time step, in ms
        tau_mem_inv: float
            voltage decay rate
        tau_syn_inv: float
            current decay rate
        v_th: float
            threshold voltage - if exceeded, an output spike is recorded

    Returns: run_cell function
        spikes: torch.Tensor
            output spikes
        voltages: torch.Tensor
            membrane voltage
        currents: torch.Tensor
            membrane current
    '''

    lif_params = LIFParameters(
        tau_mem_inv=tau_mem_inv,
        tau_syn_inv=tau_syn_inv,
        v_th=v_th
    )
    cell = LIFCell(p=lif_params, dt=dt_ms*0.001)

    return  run_cell(cell, torch.tensor(input_data))


def lif_recurrent_neuron_model(input_data=generate_input_spikes(200, 'constant', 20, 200, 1),
                              dt_ms=1, tau_mem_inv=100, tau_syn_inv=200, v_th=1, **kwargs):
    '''
    Function that calculates the recurrent Leaky Integrate and Fire neuron model from norse.torch.
    The input order is standardized for all neuron_model functions: dt_ms, time_steps, input_data,
    followed by all actual function parameters.

    Arguments:
        input_data: np.array
            input spike pattern, as generated by generate_input_spikes; len == time_steps
        dt_ms: float
            size of a time step, in ms
        tau_mem_inv: float
            voltage decay rate
        tau_syn_inv: float
            current decay rate
        v_th: float
            threshold voltage - if exceeded, an output spike is recorded

    Returns: run_cell function
        spikes: torch.Tensor
            output spikes
        voltages: torch.Tensor
            membrane voltage
        currents: torch.Tensor
            membrane current
    '''

    lif_params = LIFParameters(
        tau_mem_inv=tau_mem_inv,
        tau_syn_inv=tau_syn_inv,
        v_th=v_th
    )
    cell = LIFRecurrentCell(
        input_size=1, hidden_size=1, p=lif_params,
        input_weights=torch.ones([1,1]), recurrent_weights=torch.ones([1,1]),
        dt=dt_ms*0.001)

    return  run_cell(cell, torch.tensor(input_data, dtype=torch.float32))


def lif_adex_neuron_model(input_data=generate_input_spikes(200, 'constant', 20, 200, 1),
                      dt_ms=1, ada_current=float(4), ada_spike=0.02, delta_T=0.5,
                      tau_ada_inv=float(2), tau_mem_inv=float(100), tau_syn_inv=float(200),
                      v_leak=float(0), v_th=float(1), v_reset=float(0), **kwargs):
    '''
    Function that calculates the Adaptive Exponential Leaky Integrate and Fire neuron model from norse.torch.
    The input order is standardized for all neuron_model functions: dt_ms, time_steps, input_data,
    followed by all actual function parameters.

    Arguments:
        input_data: np.array
            input spike pattern, as generated by generate_input_spikes; len == time_steps
        dt_ms: float
            size of a time step, in ms
        ada_current: adaptation coupling parameter
        ada_spike: spike triggered adaptation parameter
        tau_ada_inv: inverse adaptation time
        tau_mem_inv: float
            voltage decay rate
        tau_syn_inv: float
            current decay rate
        v_th: float
            threshold voltage - if exceeded, an output spike is recorded

    Returns: run_cell function
        spikes: torch.Tensor
            output spikes
        voltages: torch.Tensor
            membrane voltage
        currents: torch.Tensor
            membrane current
    '''

    adex_params = LIFAdExParameters(
        adaptation_current=ada_current,
        adaptation_spike=ada_spike,
        delta_T=delta_T,
        tau_ada_inv=tau_ada_inv,
        tau_syn_inv=tau_syn_inv,
        tau_mem_inv=tau_mem_inv,
        v_leak=torch.as_tensor(v_leak),
        v_th=torch.as_tensor(v_th),
        v_reset=torch.as_tensor(v_reset)
    )
    cell = LIFAdExCell(p=adex_params, dt=dt_ms*0.001)

    return  run_cell(cell, torch.tensor(input_data))


def izhikevich_neuron_model(input_data=generate_input_spikes(200, 'constant', 20, 200, 1),
                            dt_ms=1, a=float(0.02), b=float(0.2), c=float(-65), d=float(2),
                            v_rest=float(-70), u_rest=float(-70), tau_inv=float(250),
                            v_th=float(30), **kwargs):
    '''
    Function that calculates the Adaptive Exponential Leaky Integrate and Fire neuron model from norse.torch.
    The input order is standardized for all neuron_model functions: dt_ms, time_steps, input_data,
    followed by all actual function parameters.

    Arguments:
        input_data: np.array
            input spike pattern, as generated by generate_input_spikes; len == time_steps
        dt_ms: float
            size of a time step, in ms
        a: ...
        b: ...
        c: ...
        d: ...
        v_rest: ...
        u_rest: ...
        tau_inv: ...
        v_th: float
            threshold voltage - if exceeded, an output spike is recorded

    Returns: run_cell function
        spikes: torch.Tensor
            output spikes
        voltages: torch.Tensor
            membrane voltage
        currents: torch.Tensor
            membrane current
    '''

    params = IzhikevichParameters(
        a=a, b=b, c=c, d=d,
        v_th=torch.as_tensor(v_th),
        tau_inv=tau_inv
    )
    spike_behavior = IzhikevichSpikingBehavior(
        p=params,
        s=IzhikevichState(
            v=torch.as_tensor(v_rest),
            u=torch.as_tensor(u_rest) * params.b,
        ))
    cell = IzhikevichCell(spike_behavior, dt=dt_ms*0.001)

    return  run_cell(cell, torch.tensor(input_data), izhikevich=True)


def n2d2_ai_neuron_model(input_data=generate_input_spikes(200, 'constant', 20, 200, 1),
                     dt_ms=1, dv_v=-1, dv_iu=-1, dv_usq=0.1, du_u=0, du_isq=-0.5,
                     v_th=8.2, v_i=-0.64, v_u=0.017, u_i=0.58, u_u=0.72,
                     **kwargs):

    n2d2_params = N2D2aiParameters(
        dv_v=torch.as_tensor(dv_v),
        dv_iu=torch.as_tensor(dv_iu),
        dv_usq=torch.as_tensor(dv_usq),
        du_u=torch.as_tensor(du_u),
        du_isq=torch.as_tensor(du_isq),
        v_th=torch.as_tensor(v_th),
        v_i=torch.as_tensor(v_i),
        v_u=torch.as_tensor(v_u),
        u_i=torch.as_tensor(u_i),
        u_u=torch.as_tensor(u_u),
    )
    cell = N2D2aiCell(p=n2d2_params, dt=dt_ms)

    return  run_cell(cell, torch.tensor(input_data), n2d2=True)
