import tempfile
import numpy as np
from skimage.transform import downscale_local_mean
from WSITools.io import WSIScan
from WSITools.utils import memory, time
from WSITools.segmentation import get_artifact_mask

class SlideImage(np.memmap):
    def __new__(cls, path: str, channel_indices: list[int]|None, scale: int):
        metadata = WSIScan.load_metadata(path)
        if channel_indices != None:
            shape = (len([c for c in channel_indices if c < metadata.c and c >= 0]), metadata.y, metadata.x)
        else:
            shape = (metadata.c, metadata.y, metadata.x)

        with tempfile.NamedTemporaryFile() as ntf:
            instance = super().__new__(cls, ntf, mode='w+', shape=shape, dtype=getattr(np, metadata.dtype))
        return instance

    def __init__(self, path: str, channel_indices: list[int]|None, scale: int):
        self.path = path
        self.metadata, image = WSIScan.load_image(path, channels=channel_indices)
        #print(self.shape, image.shape, channel_indices)
        self[:,:,:] = image
        self.scale = scale
        self.scaled_image = self.downscale(self, self.scale) if self.scale > 1 else image
        self.scaled_physical_size = (str(self.scale*self.metadata.size_per_pixel[0]), str(self.scale*self.metadata.size_per_pixel[1]))
        self.channel_names = [v for i, v in enumerate(self.metadata.channel_names) if i in channel_indices]

    def segment_tissue(self):
        self.tissue_gdf = get_artifact_mask(self)

    def save(self, output_path: str):
        WSIScan.save_image(self, output_path, self.channel_names, self.metadata.size_per_pixel, self.metadata.size_unit)

    @staticmethod
    @memory
    @time
    def downscale(image: np.ndarray, n: int=3):
        outshape = list(image.shape)
        outshape[-2] = outshape[-2]//n
        outshape[-1] = outshape[-1]//n
        x0 = (image.shape[-2]%n)//2
        x1 = image.shape[-2]-((image.shape[-2]%n)-x0)
        y0 = (image.shape[-1]%n)//2
        y1 = image.shape[-1]-((image.shape[-1]%n)-y0)
        with tempfile.NamedTemporaryFile() as ntf:
            downscaled = np.memmap(ntf, mode='w+', shape=tuple(outshape), dtype=image.dtype)
        if len(outshape) == 2:
            downscaled[:,:] = downscale_local_mean(image[x0:x1,y0:y1], (n,n))
        elif len(outshape) == 3:
            for c in range(outshape[0]):
                downscaled[c,:,:] = downscale_local_mean(image[c,x0:x1,y0:y1], (n,n))
        downscaled.flush()
        return downscaled

class FluorescenceImage(SlideImage):
    def __new__(cls, path: str, whitelist: list[str]|None, scale: int):
        original_channel_names = WSIScan.load_metadata(path).channel_names
        nuclei_channel_indices= [i for i, v in enumerate(original_channel_names) if FluorescenceImage._channel_in_whitelist(v, ['Nucleus'])]
        af_channel_indices= [i for i, v in enumerate(original_channel_names) if FluorescenceImage._channel_in_whitelist(v, ['AF1'])]
        marker_channel_indices = [i for i, v in enumerate(original_channel_names) if v.count('_')>1 and FluorescenceImage._channel_in_whitelist(v, whitelist) and not FluorescenceImage._channel_in_whitelist(v, ['Nucleus', 'AF1'])]
        instance = super().__new__(cls, path, nuclei_channel_indices + af_channel_indices + marker_channel_indices, scale)
        return instance
        
    def __init__(self, path: str, whitelist: list[str]|None, scale: int):
        whitelist = whitelist if whitelist else []
        original_channel_names = WSIScan.load_metadata(path).channel_names
        nuclei_channel_indices= [i for i, v in enumerate(original_channel_names) if FluorescenceImage._channel_in_whitelist(v, ['Nucleus'])]
        af_channel_indices= [i for i, v in enumerate(original_channel_names) if FluorescenceImage._channel_in_whitelist(v, ['AF1'])]
        marker_channel_indices = [i for i, v in enumerate(original_channel_names) if v.count('_')>1 and FluorescenceImage._channel_in_whitelist(v, whitelist) and not FluorescenceImage._channel_in_whitelist(v, ['Nucleus', 'AF1'])]
        channel_indices = nuclei_channel_indices + af_channel_indices + marker_channel_indices
        channel_indices.sort()
        super().__init__(path, channel_indices, scale)
        self.whitelist = whitelist
        self.marker_channel_indices = marker_channel_indices
        self.nuclei_channel_index = None if len(nuclei_channel_indices) < 1 else nuclei_channel_indices[0]
        self.af_channel_index = None if len(af_channel_indices) < 1 else af_channel_indices[0]
        self.index_conversion = [channel_indices.index(i) if i in channel_indices else -1 for i in range(len(original_channel_names))]
        self.nuclei_channel = self.scaled_image[self.nuclei_channel_index,:,:] if self.nuclei_channel_index != None else None
        self.af_channel = self.scaled_image[self.af_channel_index,:,:] if self.af_channel_index != None else None
        self.marker_channels = self.scaled_image[[self.index_conversion[c] for c in self.marker_channel_indices],:,:]

    @staticmethod
    def _channel_in_whitelist(s: str, whitelist: list[str]|None=None):
        if whitelist:
            for b in whitelist:
                if s.count(b) > 0:
                    return True
            return False
        else:
            return True

    def segment_tissue(self):
        self.tissue_gdf = get_artifact_mask(self)

class BrightfieldImage(SlideImage):
    def __new__(cls, path: str, scale: int):
        instance = super().__new__(cls, path, None, scale)
        return instance
    def __init__(self, path: str, scale: int):
        channel_indices = [0, 1, 2]
        super().__init__(path, channel_indices, scale)

    def _RGB_to_staining_channels(image: np.ndarray, staining_type: str|None) -> np.ndarray:
        return image