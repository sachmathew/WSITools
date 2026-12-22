import numpy as np
import tempfile
from skimage.filters.rank import median
from skimage.morphology import disk, remove_small_holes
from WSITools.utils import memory, time
median = memory(time(median))

@memory
@time
def denoise(image, denoise_radius, mask=None, mean_intensity_output=16384):
    gamma = np.log(np.mean(image))/np.log(mean_intensity_output)
    denoised = np.round(image**gamma).astype(np.uint16)
    denoised = median(denoised, footprint=disk(denoise_radius), mask=mask)
    denoised = np.clip(denoised - np.min(denoised[denoised>0].astype(np.float64)), 0, None)
    return denoised

@memory
@time
def subtract_crosstalk(image, channel_to_subtract_index: int, w=1.0):
    with tempfile.NamedTemporaryFile() as ntf:
        subtracted = np.memmap(ntf, mode='w+', shape=image.shape, dtype=np.uint16)
    temp_subtract = median(image.scaled_image[channel_to_subtract_index,:,:], disk(1))
    ninetieth_percentile = np.percentile(temp_subtract, 90)
    indices = np.nonzero(temp_subtract == ninetieth_percentile)
    for c in range(subtracted.shape[0]):
        if c == channel_to_subtract_index:
            subtracted[c,:,:] = image[c,:,:]
            continue
        temp_source = median(imagescaled_image[c,:,:], disk(1))
        tenth_percentile_gt_zero = np.percentile(temp_source[temp_source>0], 10)
        w = np.clip((np.median(temp_source[indices])-tenth_percentile_gt_zero)/ninetieth_percentile, 0, None)
        subtracted[c,:,:] = np.clip(image[c,:,:] - w*image[channel_to_subtract_index,:,:], 0, None).astype(np.uint16)
    subtracted.flush()
    return subtracted

@memory
@time
def normalize(image, mask=None, denoise_radius=2, bg_radius=60, comparison=False, channels=[], channel_names=[]):
    '''
    with tempfile.NamedTemporaryFile() as ntf:
        denoised = np.memmap(ntf, mode='w+', shape=image.shape, dtype=np.uint16)
    with tempfile.NamedTemporaryFile() as ntf:
        bg = np.memmap(ntf, mode='w+', shape=image.shape, dtype=np.uint16)
    with tempfile.NamedTemporaryFile() as ntf:
        temp = np.memmap(ntf, mode='w+', shape=image.shape[1:], dtype=np.int16)
    '''
    with tempfile.NamedTemporaryFile() as ntf:
        normalized = np.memmap(ntf, mode='w+', shape=(2*image.shape[0], *image.shape[1:]) if comparison else image.shape, dtype=np.uint16)
    channels = np.asarray(range(image.shape[0])) if len(channels)==0 else channels
    for c in channels:
        print(channel_names[c] if channel_names else c)
        denoised = denoise(image[c,:,:], denoise_radius, mask=mask).astype(np.uint16)
        bg = median(denoised, disk(bg_radius), mask=mask).astype(np.int16)
        temp = np.clip((denoised-bg)*(1 if mask is None else mask), 0, None)
        if comparison:
            normalized[2*c,:,:] = image[c,:,:]
            normalized[2*c+1,:,:] = temp
        else:
            normalized[c,:,:] = temp
        normalized.flush()
    return normalized
