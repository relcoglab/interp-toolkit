
from xml.parsers.expat import model

import torch
import transformer_lens
from typing import Optional, List, Union, Tuple
import einops
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.hook_points import HookPoint
from pathlib import Path
import json
import os
from dotenv import load_dotenv
from typing import Literal
import gc
import numpy as np
import re
import warnings
from contextlib import suppress
import circuitsvis as cv
# from xml.parsers.expat import model




ROOT_PATH = Path(__file__).resolve().parent

torch.set_grad_enabled(False)

TRANSFORMERLENS_HF_RETRY=1

MODEL_FAMILY = ''

#ENV UTILS

def check_environment():
    """Checks if the required environment variables are set."""
    required_vars = ["HF_HOME", "HF_TOKEN"]
    missing_vars = [var for var in required_vars if os.environ.get(var) is None]
    if missing_vars:
        raise EnvironmentError(f"Missing required environment variables: {', '.join(missing_vars)}")
    else:
        # Check the environment variables...
        print(
            f"Hugging face cache inside the dockerfile "
            f"lives at {os.environ.get('HF_HOME')}"        )
        secret_token = os.environ.get("HF_TOKEN")
        redacted = f"{secret_token[:3]}...{secret_token[-3:]}"  
        print(f"Hugging face token is {redacted}")

def load_environment_variables():
    """Loads environment variables from a .env file."""
    load_dotenv()

    if not load_dotenv():
        print("Could not find dotenv file...")
    else:
        print("Successfully loaded dotenv file. ", end="")
        print(f"Environment PROJECT={os.environ.get('PROJECT')}")


#PROMPT UTILS

def load_chat_template(model_name, template_path=None):
    """
    Reads chat_templates.json and returns the template for the given model name.
    """
    if template_path is None:
        template_path = ROOT_PATH /"chat_templates.json"
    template_path = Path(template_path)


    if not template_path.exists():
        raise FileNotFoundError(f"Could not find template file: {template_path}")

    with open(template_path, "r") as f:
        templates = json.load(f)

    if model_name not in templates:
        raise KeyError(
            f"No chat template for '{model_name}'. Available: {list(templates.keys())}"
        )

    return templates[model_name]


def create_prompt(model_family, system_message, user_message):
    """Pulls up the appropriate template for the model family from chat template library stored in 
    chat_templates and formats it with the system and user messages. 
    Suggested use is to loop through stimuli overtop this function."""

    try:
        template = load_chat_template(model_family)
    except Exception as e:
        print(f"Error loading chat template: {e}")
        return None

    final_prompt = template.format(system_prompt = system_message, user_prompt=user_message)
    #return the result
    return final_prompt


#GPU UTILS

def test_gpus():
    if torch.cuda.is_available():
        print(f"Number of GPUs available: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            print(f"GPU {i}: {gpu_name}")
            # Allocate a tensor on each GPU to test if it's functioning properly
            try:
                x = torch.randn((1000, 1000), device=f"cuda:{i}")
                print(f"Successfully created tensor on GPU {i}")
            except Exception as e:
                print(f"Failed to create tensor on GPU {i}: {e}")
    else:
        print("No GPUs are available.")

def clear_gpu_memory():
    #if GPU memory error, clear the GPU cache. If not working, restart the kernel / juypter notebook
    gc.collect()
    torch.cuda.empty_cache()
    torch.set_grad_enabled(False)

# DISK UTILS

def delete_hf_model_cache(model_path):
    cache_name = "models--" + model_path.replace("/", "--")
    cache_path = os.path.join(HF_HUB_CACHE, cache_name)
    if os.path.exists(cache_path):
        shutil.rmtree(cache_path, ignore_errors=True)
        print(f"  removed disk cache: {cache_path}")
    else:
        print(f"  no disk cache at: {cache_path}")

#PLOT UTILS

def save_attn_to_html(model, activation_tensor, input_text, filename_path):
    """
    Save attention patterns to an HTML file.

    Parameters:
    - activation_tensor: tensor which includes the attention patterns.
    - input_text: The input text corresponding to the attention patterns.
    - filename: The path and name of the output HTML file to write to.
    """
   
    # extract the attention pattern from the activation tensor - remove the batch dimension
    attention_pattern = activation_tensor[:, 0, :, :].detach().float().cpu().numpy()

    # Convert the input text to string tokens
    tokens = model.to_str_tokens(input_text)

    html_content = cv.attention.attention_patterns(tokens=tokens, attention=attention_pattern)
    
    with open(filename_path, "w") as f:
        f.write(str(html_content))

def imshow(tensor, renderer=None, xaxis="", yaxis="", **kwargs):
    px.imshow(
        utils.to_numpy(tensor),
        color_continuous_midpoint=0.0,
        color_continuous_scale="RdBu",
        labels={"x": xaxis, "y": yaxis},
        **kwargs,
    ).show(renderer)


def line(tensor, renderer=None, xaxis="", yaxis="", **kwargs):
    px.line(y=utils.to_numpy(tensor), labels={"x": xaxis, "y": yaxis}, **kwargs).show(renderer)


def scatter(x, y, xaxis="", yaxis="", caxis="", renderer=None, **kwargs):
    x = utils.to_numpy(x)
    y = utils.to_numpy(y)
    px.scatter(y=y, x=x, labels={"x": xaxis, "y": yaxis, "color": caxis}, **kwargs).show(renderer)

#MODEL BASICS

def load_model(
    model_name: str,
    device: str,
    model_family: str,
    checkpoint_path: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
    **kwargs
):
    """The load_model function allows loading in a transformer model onto a specified CUDA device using TransformerLens."""

    # Set the model family as a global variable
    global MODEL_FAMILY
    MODEL_FAMILY = model_family

    try:
        device = torch.device(device)
        

        if checkpoint_path:
            model = TransformerBridge.boot_transformers(
                model_name,
                checkpoint=checkpoint_path,
                device=device,
                dtype=dtype,
                **kwargs
            )
        else:       
            model = TransformerBridge.boot_transformers(
            model_name,
            device=device,
            dtype=dtype,
            **kwargs
        )

        # Move model to device
        model.to(device)
        print(f"Model '{model_name}' loaded successfully on {device}.")

        model.enable_compatibility_mode(no_processing=True)
        model.tokenizer.padding_side = 'left'
        model.tokenizer.pad_token = model.tokenizer.eos_token
        model.cfg.device = device # store the device in the model for later use

        
        return model

    except Exception as e:
        raise RuntimeError(f"Problem with loading model '{model_name}': {str(e)}")


def return_model_parameters(model):
    """
    Returns a dictionary of model parameters with their names and shapes.
    
    Args:
        model: The model from which to extract parameters.
        
    Returns:
        A dictionary where keys are parameter names and values are their shapes.
    """
    param_dict = {}
    for name, param in model.named_parameters():
        param_dict[name] = param.shape
    return param_dict

def generate(model, input_text: str, max_new_tokens: int = 50) -> str:
    """The generate function takes a model and an input string, and generates text based on the input using the model's generate method."""
    tokens = model.to_tokens(input_text)
    generated_tokens = model.generate(tokens, max_new_tokens=max_new_tokens, device=model.cfg.device)
    generated_text = model.to_string(generated_tokens)
    return generated_text

## ACTIVATION UTILS

def get_hook_dimensions(hook_name: str) -> Tuple[str, ...]:
    """Return the typical axis names for a standard TransformerLens hook.

    Accepts a hook suffix such as ``attn.hook_pattern`` or a full cache key
    such as ``blocks.0.attn.hook_pattern``. The dimensions describe an
    unsliced activation with its batch dimension present; actual cache shapes
    can differ by model and caching options. Raises ValueError for unsupported
    names rather than guessing their dimensions.

    Author: Copilot
    """
    residual = ("batch", "token position", "d_model")
    head_vector = ("batch", "token position", "head", "d_head")
    pattern = ("batch", "head", "token position", "token position")
    mlp = ("batch", "token position", "d_mlp")
    scale = ("batch", "token position", "1")

    layer_hooks = {
        **{f"hook_{name}": residual for name in (
            "resid_pre", "resid_mid", "resid_post", "attn_out", "mlp_out"
        )},
        **{f"attn.hook_{name}": head_vector for name in ("q", "k", "v", "z")},
        **{f"attn.hook_{name}": pattern for name in ("pattern", "attn_scores")},
        "attn.hook_result": ("batch", "token position", "head", "d_model"),
        **{f"mlp.hook_{name}": mlp for name in ("pre", "post", "mid")},
        **{f"{name}.hook_normalized": residual for name in ("ln1", "ln2", "mlp.ln")},
        **{f"{name}.hook_scale": scale for name in ("ln1", "ln2", "mlp.ln")},
    }
    global_hooks = {
        "hook_embed": residual,
        "hook_pos_embed": residual,
        "ln_final.hook_normalized": residual,
        "ln_final.hook_scale": scale,
    }
    layer_match = re.fullmatch(r"blocks\.[0-9]+\.(.+)", hook_name)
    if layer_match:
        dimensions = layer_hooks.get(layer_match.group(1))
    else:
        dimensions = layer_hooks.get(hook_name) or global_hooks.get(hook_name)
    if dimensions is None:
        raise ValueError(f"Unsupported hook name: {hook_name!r}")
    return dimensions


def get_activations(
    model: transformer_lens.model_bridge.transformer_bridge.TransformerBridge,
    input_text: Union[str, List[str]], 
    token_pos: Union[int, tuple] = None,
    hook_type_filter: str = None,
    stop_at_layer: int = None) -> torch.Tensor:

    
    """Given some model and input,
      the get_activations function retrieves the hidden layers in the residual stream.
      
      model: TransformerBidge model object
      input_text: the (fully formatted) input prompt for the model or list of prompts for batch processing
      hook_type_filter: name filter to specify the type of hook to use for extracting activations; 
      stop_at_layer: the layer at which to stop extracting activations (if None, returns all)
      token_pos: the token position from which to extract activations (if none returns all)
      
      returns  cache, logits:
        cache: a dict containing tensors, keyed by name         
        logits: a tensor containing the logits for the specified layer and token position

        This basically returns any number of hook points simultaneously. 
        To get tensors out of the cache, must filter by name and turn into a list of tensors.
        Use filter_activation_cache() to return tensors for singular hook points.
      """

    #tokenize the prompt input
    #tokens must bea list of tokenized inputs, one for each prompt in the batch
    if isinstance(input_text, str):
        input_text = [input_text]
    tokens = model.to_tokens(input_text) 


    # run model with cache to collect activations and logits
    # note: using the names filter saves memory so we add it directly here
    # same with token positions: note you can pass a tuple to get a slice 

    if(hook_type_filter is None):
            hook_type_filter = ".*"  # Match all if no filter is provided

    #there is an annoying user warning generated when hook types are filtered that we want to ignore
    with warnings.catch_warnings():

        warnings.filterwarnings('ignore', category=UserWarning)

        logits, cache = model.run_with_cache(tokens,
                                          remove_batch_dim=False, 
                                          device=model.cfg.device, 
                                          pos_slice=token_pos,
                                          stop_at_layer=stop_at_layer,
                                          names_filter = lambda s: bool(re.search(hook_type_filter, s)))


    return cache,logits

def filter_activation_cache(cache, model,hook_name: str, layer=None):


    """filter_activation_cache: Takes an activation cache (a dictionary object) as returned by get_activations
      and returns a list of tensors for a specific, unique hook name. 
    The name must be unique, otherwise the tensor object will be uninterpretable. 
    Provide the requested hook name (must be exact) and an activation_cache object.
    Use a lookup helper like utils.get_act_name, to pass a shorthand hook name.
    Returns a list of tensors indexed by layer, batch, and token position. 
    These will vary in size; dimensionality of the return tensor is printed.
    The activation cache dimensions vary by the component type. We return 
    some helpful messages to help. 
    """

    key_prefix = 'blocks' #this seems to not ever change but tbd

    #if requesting a specific layer, check that layer is valid, then return the cache
    if layer is not None:

        if layer < 0 or layer >= model.cfg.n_layers:
            raise ValueError(f"layer must be between 0 and {model.cfg.n_layers-1}")
        
        key = f"{key_prefix}.{layer}.{hook_name}"

        if key in cache:
            layer_cache = cache[key]
            activations = layer_cache
            layers_with_key = layer
            cache_dims = layer_cache.shape
        else:
           print(f'Error: key not found in cache for layer {l}. Skipping.')

        print(f"Returning tensor with dimensions: {len(activations)} layers, and the following shape for each layer: {cache_dims}")
        print(f"Given the cache hook name provided, these are expected to represent: {get_hook_dimensions(hook_name)}")
             
        

    #if requesting all layers, loop through all that have this key.
    else:
        

        #first, determine which layers have this key.
        layers_with_key = [l for l in range(model.cfg.n_layers) if f"{key_prefix}.{l}.{hook_name}" in cache]
        layers_without_key = [l for l in range(model.cfg.n_layers) if f"{key_prefix}.{l}.{hook_name}" not in cache]


        print(f"Layers numbers found in cache with this key: {layers_with_key}")


        #if no layers with key found, return error
        if not layers_with_key:
            print(f"Warning: No layers found in cache with hook name '{hook_name}'. Returning an empty tensor.")
            return torch.empty((0, 0, 0, 0), device=model.cfg.device)
        
        #if there is at least one layer with the key, get the first layer's cache to extract dimensions
        #-- we expect these to be the same throughout.
        else: 
            test_key = f"{key_prefix}.{layers_with_key[0]}.{hook_name}"
            cache_dims  = cache[test_key].shape 

            #predefine activations list with tensors of zeros of the size cache_dims for all layers
            activations = cache[test_key].new_zeros((model.cfg.n_layers, *cache_dims))

            # next, retrieve the caches from those layers  and add to activations list indexed by layer number
            for l in layers_with_key:

                this_key = f"{key_prefix}.{l}.{hook_name}"
                layer_cache = cache[this_key]  

            #     #throw error if there is any dimensionality inconsistency across layers with this key
                assert layer_cache.shape == cache_dims, f"Error: Inconsistent dimensions found in cache at layer {l}. Expected {cache_dims}, got {layer_cache.shape}."
               
            #     #add the layer cache to the activations list at the index corresponding to the layer number
                activations[l] = layer_cache

        #print dimensions of the return object 
        #check what kind of cache object are we returning and use a helper function to return an explanation of the dimensionality
        
        print(f"Returning tensor with dimensions: {len(activations)} layers, and the following shape for each layer: {cache_dims}")
        print(f"Given the cache hook name provided, these are expected to represent: {get_hook_dimensions(hook_name)}")
     

  

        # activations = torch.stack(activations, dim=0)  


    return activations

def get_pooled_activations(model, 
                           prompt: str,
                           token_pos_indices: tuple[int], 
                           hook_name: str):
    """
    Get activations for a given prompt and layer, pooling across specified token positions.
    
    Args:
        model: The model from which to extract activations.
        prompt: The (fully formatted) input prompt for the model.
        layer: The layer from which to extract activations.
        token_pos_indices: a range of token position indices to pool over.
        hook_name: The exact name of the hook to use for extracting activations.
        Must be one of: resid_pre, resid_mid, resid_post, attn_out, mlp_out, embed,
        pos_embed, normalized -- do NOT use for attention as it assumes specifically dimensionality.
        
    Returns:
        A tensor containing the pooled activations across the specified token positions.
    """

    #chek that hook_name is valid for the model
    # it must be one of: resid_pre, resid_mid, resid_post, attn_out, mlp_out, embed,
    # pos_embed, normalized -- do NOT use for attention as it assumes specifically dimensionality.
    valid_hook_names = ['hook_resid_pre', 'hook_resid_mid', 'hook_resid_post', 'hook_attn_out', 'hook_mlp_out', 'hook_embed', 'hook_pos_embed', 'hook_normalized']
    if hook_name not in valid_hook_names:
        raise ValueError(f"Invalid hook_name '{hook_name}'. Must be one of: {valid_hook_names}")

    #pass a single or a batch of prompts, a range of token indices, and 
    activation_cache, _ = get_activations(model = model, 
                                           input_text = prompt,
                                           token_pos=token_pos_indices,
                                           hook_type_filter=hook_name)

    
    activation_tensor = filter_activation_cache(activation_cache, 
                                                model=model, 
                                                hook_name=hook_name)
    # print(f"Activation tensor shape: {activation_tensor.shape} (layers, batch, tokens, d_model)")
    
    # Pooling by taking the mean across the token position dimension
    pooled_activations_tensor = torch.mean(activation_tensor, dim=-2) 
    these_dims = pooled_activations_tensor.shape
    print(f"Returning residual stream tensor with dimensions:  {these_dims[0]} layers, {these_dims[1]} prompt batch(es), {these_dims[2]} activation dimensions")
       
    
    return pooled_activations_tensor

### FUNCTIONALITY FOR MEANS DIFFERENCE VECTOR EXTRACTION AND PROJECTION

def extract_activation_vector(model,
                            model_family: str,
                            positive_stimuli: list[str],
                            negative_stimuli: list[str], 
                            token_indices_positive: list[tuple[int]], 
                            token_indices_negative: list[tuple[int]], 
                            hook_name: str,
                            system_message: str = '') -> dict:
        
        
    """
    Defines an activation vector using a means-difference approach.
    Produces a mean activation vector for a positive set of stimuli and a mean activation vector for a negative set of stimuli,
    and then subtracts the two to produce a direction vector. 
    Provide list of positive and negative stimuli and token positions from which to extract the activations.

    Args:
    positive_stimuli: the list of positive stimuli.
    negative_stimuli: the list of negative stimuli.
    token_indices_positive: the list of token positions for the positive stimuli.
    token_indices_negative: the list of token positions for the negative stimuli.
    hook_name: the exact name of hook to use for extracting activations.
    layer: the layer from which to extract activations.
    system_message: an optional system message to include in all stimuli.

    Returns: a single tensor containing the direction vector, with dimensions (n_layers, d_model).

    To get this across multiple layers, loop through layers with a higher level function and aggregate.
    """


    all_positive_activations = []


    for stim in positive_stimuli:

        #define the prompt and fit into chat template
        this_prompt = create_prompt(model_family, system_message, stim)

        #identify the range of token positions to pool over (could be one token position)
        these_token_inds = (token_indices_positive[positive_stimuli.index(stim)][0], token_indices_positive[positive_stimuli.index(stim)][1])
  
        #get the pooled activations across this range of tokens
        this_pooled_activation = get_pooled_activations(model = model, 
                                                        prompt=this_prompt, 
                                                        token_pos_indices=these_token_inds,                                                          
                                                        hook_name=hook_name)

        #add to list of mean activations
        all_positive_activations.append(this_pooled_activation[:,0,:]) #remove the batch dimension, which is 1 because we are only passing one prompt at a time
    
    #create average of the positive activations across all positive stimuli--ie., take mean across the stimulus dimension. 
    #this has shape: n_stim, n-layers, d_model. We want to average across the n_stim dimension, which is 0
    mean_positive_activation = torch.stack(all_positive_activations).mean(0)
    


    #loop through all negative stimuli and collect activations
    all_negative_activations = []
    for stim in negative_stimuli:

        #define the prompt and fit into chat template
        this_prompt = create_prompt(model_family, system_message, stim)

        #identify the range of token positions to pool over (could be one token position)
        these_token_inds = (token_indices_negative[negative_stimuli.index(stim)][0], token_indices_negative[negative_stimuli.index(stim)][1])

        #get the pooled activations across this range of tokens
        this_pooled_activation = get_pooled_activations(model = model, 
                                                        prompt=this_prompt, 
                                                        token_pos_indices=these_token_inds,                                                          
                                                        hook_name=hook_name) #add to list of mean activations
        
        all_negative_activations.append(this_pooled_activation[:,0,:]) #remove the batch dimension, which is 1 because we are only passing one prompt at a time

    #create average of the negative activations across all negative stimuli
    #this has shape: n_stim, n-layers, d_model. We want to average across the n_stim dimension, which is 0
    mean_negative_activation = torch.stack(all_negative_activations).mean(0)

    #calculate the direction vector by subtracting the mean negative activation from the mean positive activation
    direction = mean_positive_activation - mean_negative_activation
    direction = direction / direction.norm()

    assert direction.shape[-1] == model.cfg.d_model, f"Error: Direction vector shape {direction.shape} does not match model dimension {model.cfg.d_model}"
    print(f"Returning tensor with dimensions:  {direction.shape[0]} layers,  {direction.shape[1]} model dimensions")
        
    del all_negative_activations, all_positive_activations, mean_negative_activation, mean_positive_activation
    gc.collect()     
    torch.cuda.empty_cache()    

    return direction 

def project_stimuli_onto_direction(stimuli: list[str],
                                model: transformer_lens.model_bridge.transformer_bridge.TransformerBridge,
                                activation_direction: torch.Tensor,
                                hook_name: str,
                                token_ind: Union[int, tuple],
                                system_message: str = '',
                                layer: int = None):

    """Project a list of stimuli onto a specific activation direction.

    Gets activation to each stimulus in list (defaut: at last token)
    Projects that activation using inner product to activation direction vector
    If no layer is specified, it will return ALL layers 
    Returns projections, which has dims (n stimuli) if a specific layer is indicated,
    otherwise has dims nstimuli, nlayers.

    Args:
    stimuli: list of stimuli to project onto the activation direction.
    activation_direction: the activation direction vector to project onto.
    hook_name: exact hook name to use for extracting activations. Must be a residual stream hook--
        this does not work for attention hooks because the dimensionality is different.
    token_ind: the token position or tuple of indices from which to extract activations;
    system_message: an optional system message to include in all stimuli.

    Returns: a tensor containing the projections of the stimuli onto the activation direction, 
    with dimensions ( n_layers,n_stimuli]) if no layer is specified, or (n_stimuli,) if a specific layer is specified.

    Note that it is weird to run this for all layers,
    because then you are projecting from each layer of the stimuli to one
    specific direction presumably derived from a specific layer.
    This use isn't recommended but maybe you want to do it for some reason. """
    
    assert activation_direction.shape[-1] == model.cfg.d_model,f"Error: Activation direction shape {activation_direction.shape} does not match model dimension {model.cfg.d_model}. Must pass a 1D vector with size = d-model."

    valid_hook_names = ['hook_resid_pre', 'hook_resid_mid', 'hook_resid_post', 'hook_attn_out', 'hook_mlp_out', 'hook_embed', 'hook_pos_embed', 'hook_normalized']
    if hook_name not in valid_hook_names:
        raise ValueError(f"Invalid hook_name '{hook_name}'. Must be one of: {valid_hook_names}")


    #batch the stimuli 
    prompts_batch = [] 
    for stim in stimuli:        
        this_prompt = create_prompt(MODEL_FAMILY, system_message, stim)
        prompts_batch.append(this_prompt)
   

    #get activations for all of the stimuli in all layers
    activation_cache, _ = get_activations(
                        model = model,
                        input_text = prompts_batch,
                        token_pos= token_ind,
                        hook_type_filter = hook_name)
    #create tensor with dimensions [n_layers, batch, tokens, d_model] 
    activation_tensor = filter_activation_cache(activation_cache, model, hook_name=hook_name)


    #check assumptions about dimensionality, [n_layers, batch, tokens, d_model]
    assert activation_tensor.shape[0] == model.cfg.n_layers, f"Error: Activation cache shape dim 0 {activation_cache.shape} does not match model number of layers {model.cfg.n_layers}."
    assert activation_tensor.shape[1] == len(prompts_batch), f"Error: Activation cache shape dim 1 {activation_cache.shape} does not match number of prompts {len(prompts_batch)}."
    assert activation_tensor.shape[3]== model.cfg.d_model, f"Error: Activation cache shape dim 3 {activation_cache.shape} does not match model dimension {model.cfg.d_model}."

   
    #collapse across the token dimension, leaving only the layer and d_model dimensions
    activation_tensor = torch.mean(activation_tensor, dim=2) 


    #normalizes the activations to unit length; applies to last dimension, which is d_model, thus the activations
    activation_norm = activation_tensor / activation_tensor.norm(dim=-1, keepdim=True)    

    #move to cpu because otherwise there is an error in numpy;it needs things on cpu for some reason
    activation_tensor = activation_tensor.float()
    activation_norm= activation_tensor / (
    activation_tensor.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).eps)) #copilot wrote this last part.
   
    activation_norm = activation_norm.detach().cpu().numpy()

    activation_direction = activation_direction.float().detach().cpu().numpy()

    assert activation_norm.ndim == 3, f"Error: Activation tensor has {activation_norm.ndim} dimensions; expected 3 dimensions (n_layers, batch, d_model)."

    #if the activation direction is provided for all layers, then project layerwise
    if activation_direction.ndim > 1 and activation_direction.shape[0] == model.cfg.n_layers:

        # project each layer's activations onto the corresponding activation direction
        for layer_idx in range(model.cfg.n_layers):

            layer_activations = activation_norm[layer_idx,:,:]
            layer_direction = activation_direction[layer_idx,:]

            layer_projections = np.inner(layer_activations, layer_direction)
            
            if layer_idx == 0:
                projections = layer_projections
            else:
                projections = np.vstack((projections, layer_projections))   

    elif activation_direction.ndim == 1:
        # project activations onto the single activation direction provided       
        projections = np.inner(activation_norm,activation_direction)


    print(f"Returning projections with dimensions: {projections.shape[0]} layers, {projections.shape[1]} prompt batch(es)")
    gc.collect()
    torch.cuda.empty_cache()

    return projections
      
### FUNCTIONALITY FOR INTERVENTIONS

def do_nothing_hook_fn(activation, hook: HookPoint):
    """do_nothing_hook_fn: a hook function that does nothing to the activation.
    
    Args:
        activation: The input activation tensor from the model.
    
    Returns:
        The same activation tensor, unchanged.
    """
    return activation

def directional_ablation_hook_fn(
    activation,
    direction,
    coefficient,
    hook: HookPoint,
):
    """directional_ablation_hook_fn: removes the component of an activation along a specific direction.
    
    Args:
        activation: The input activation tensor from the model.
        hook: The hook point where this function is applied.
        direction: The nonzero direction vector to ablate; it is normalized before use.
        coefficient: A scalar that determines how much of the projection to remove from the activation.   
    
    
    """

    proj = einops.einsum(activation, direction.view(-1, 1), '... d_act, d_act single -> ... single') * direction
    
    new_activation = activation - (coefficient * proj)

    return new_activation

def activation_addition_hook_fn(
    activation,   
    direction,
    hook: HookPoint,
):
    """Add direction vector to activation"""
    return activation + (1 * direction)

def activation_subtract_hook_fn(
    activation,   
    direction,
     hook: HookPoint,
):
    """Subtract direction vector from activation"""
    return activation - (1 * direction)



def get_generations_with_hooks(
    model: transformer_lens.model_bridge.transformer_bridge.TransformerBridge,
    prompts: Union[str, List[str]],
    fwd_hooks: tuple,
    max_tokens_to_generate: int
) -> List[str]:

    
    """get_generations_with_hooks: function to get model generations with hooks in batches.
    
    Args:
        model: The TransformerLens model object.
        prompts: A string or list of strings representing the prompts to generate from.
        fwd_hooks: A tuple of forward hooks to apply during generation. Each hook should be
            a tuple containing the hook name and the corresponding hook function, 
            e.g.,  ('blocks.1.attn.hook_pattern', my_hook_function).
        max_tokens: The maximum number of tokens to generate for each prompt.

    returns the model logits and generated text for each prompt in the batch. The generated text is returned as a list of strings.
    
    """

  
    model.reset_hooks() 

    response = ''

    #tokenize the prompt input and ensure it is a list
    if isinstance(prompts, str):
        prompts = [prompts]

    prompts_batch = [] 
    for stim in prompts:        
        this_prompt = create_prompt(MODEL_FAMILY, '', stim)
        prompts_batch.append(this_prompt)
   
    #dims are:  [batch, seq_len]

    input_tokens = model.to_tokens(prompts_batch)


    all_tokens = torch.zeros(
        (input_tokens.shape[0], input_tokens.shape[1] + max_tokens_to_generate), 
        dtype=torch.long, 
        device=input_tokens.device
    )
    all_tokens[:, :input_tokens.shape[1]] = input_tokens



    try:

    #TO DISCUSS: why this vs output_tokens = model.generate(tokens)?
    #TO DO: consider doing compilation of the model if we are doing repeated calls.
    # https://transformerlensorg.github.io/TransformerLens/content/hook_system.html

        for i in range(max_tokens_to_generate):

            new_tokens = all_tokens[:, :-max_tokens_to_generate + i]
       
            new_logits = model.run_with_hooks(
                        new_tokens,
                        return_type="logits",
                        fwd_hooks=fwd_hooks)
            next_tokens = new_logits[:, -1, :].argmax(dim=-1)  # greedy sampling
            all_tokens[:, -max_tokens_to_generate + i] = next_tokens


        response = model.to_string(all_tokens)
        # print(new_logits.shape)
        final_logits = new_logits[:, -1, :]

    except Exception as e:
        print(f"Error during generation for batch {i}: {str(e)}")
     
    torch.cuda.empty_cache()
        
    return response, final_logits
        
        