from tifffile import TiffFile, TiffWriter, imread
from xmltodict import parse
import tempfile
import numpy as np
import os
from skimage.transform import downscale_local_mean

from WSITools.utils import memory, time

class WSIMetadata():
    def __init__(self, extension:str, c: int, x: int, y: int, size_per_pixel, size_unit, channel_names, dtype):
        self.extension = extension
        self.c = c
        self.x = x
        self.y = y
        self.size_per_pixel = size_per_pixel
        self.size_unit = size_unit
        self.channel_names = channel_names
        self.dtype=dtype

class WSIScan():
    @staticmethod
    def load_metadata_OMETIFF(image_path: str):
        with TiffFile(image_path) as tif:
            metadata = parse(tif.ome_metadata)
            return WSIScan.parse_metadata_OMETIFF(metadata)

    @staticmethod
    def parse_metadata_OMETIFF(metadata):
        metadata = metadata['OME']['Image']['Pixels']
        size_per_pixel = (float(metadata['@PhysicalSizeX']), float(metadata['@PhysicalSizeY']))
        size_unit = (metadata['@PhysicalSizeXUnit'], metadata['@PhysicalSizeYUnit'])
        channel_names = [c['@Name'] for c in metadata['Channel']]
        dtype = metadata['@Type']
        return WSIMetadata('OMETIFF', int(metadata['@SizeC']), int(metadata['@SizeX']), int(metadata['@SizeY']), size_per_pixel, size_unit, channel_names, dtype)

    @staticmethod
    def load_metadata_SVS(image_path: str):
        with TiffFile(image_path) as tif:
            metadata = dict(item.split(" = ", 1) for item in tif.pages[0].description.split("|")[1:] if " = " in item)
            return WSIScan.parse_metadata_SVS(metadata)

    @staticmethod
    def parse_metadata_SVS(metadata):
        size_per_pixel = (0.325, 0.325)
        size_unit = ('μm', 'μm')
        channel_names = ['R', 'G', 'B']
        dtype = 'uint8'
        return WSIMetadata('SVS', 3, int(metadata['OriginalHeight']), int(metadata['OriginalWidth']), size_per_pixel, size_unit, channel_names, dtype)

    def load_metadata(image_path: str):
        if image_path.endswith('.ome.tif') or image_path.endswith('.ome.tiff'):
            return WSIScan.load_metadata_OMETIFF(image_path)
        elif image_path.endswith('.svs'):
            return WSIScan.load_metadata_SVS(image_path)
        else:
            return None
    
    @staticmethod
    @memory
    @time
    def load_image(image_path: str, channels=None, metadata=None):
        with TiffFile(image_path) as tif:
            metadata = WSIScan.load_metadata(image_path) if metadata is None else metadata
            channels = [c for c in channels if c < metadata.c and c >= 0] if channels else list(range(metadata.c))
            shape = (len(channels), metadata.y, metadata.x)
            with tempfile.NamedTemporaryFile() as ntf:
                image = np.memmap(ntf, mode='w+', shape=shape, dtype=getattr(np, metadata.dtype))
            if metadata.extension == 'OMETIFF':
                channel_counter = 0
                for c, channel in enumerate(tif.pages):
                    if c in channels:
                        image[channel_counter, :, :] = channel.asarray()[:, :]
                        channel_counter+=1
            elif metadata.extension == 'SVS':
                for c, channel in enumerate(tif.pages):
                    if c == 0:
                        image[:, :, :] = np.moveaxis(channel.asarray(), -1, 0)
            image.flush()
        if image is not None:
            print(f"file: {image_path}\nsize: {os.path.getsize(image_path)/float(2**30)} GiB, shape: {image.shape}")
            return metadata, image
        else:
            print(f"ERROR: invalid image \'{image_path}\'")

    @staticmethod
    @memory
    @time
    def save_image(out_image: np.ndarray, output_path: str, channel_names: list[str], physical_size, physical_size_units):        
        assert '.ome.tif' in str(output_path)
        assert physical_size[0] == physical_size[1]
        pixelsize = physical_size[0]
        is_brightfield = out_image.shape[0] == 3 and out_image.dtype == np.uint8
        out_image = out_image[np.newaxis, :, :] if len(out_image.shape) == 2 else out_image

        metadata={
            'Creator': 'WSITools',
            'axes': 'CYX',
            'SignificantBits': 10,
            'PhysicalSizeX': pixelsize,
            'PhysicalSizeXUnit': 'µm',
            'PhysicalSizeY': pixelsize,
            'PhysicalSizeYUnit': 'µm',
            'Channel': {'Name': channel_names},
            'Plane': {'PositionX': [0.0] * 16, 'PositionXUnit': ['µm'] * 16}}
    
        subifds = np.clip(np.ceil(np.log2(np.max(out_image.shape[1:])/1024)).astype(int), 0, None)
        tile_size = tuple(16*np.ceil(np.array(out_image.shape[1:]) /(2**subifds)/16).astype(int))
        options = {
            'photometric': 'RGB' if is_brightfield else 'MINISBLACK',
            'tile': tile_size,
            'compression': 'ZLIB',
            'resolutionunit': 'CENTIMETER'}
    
        with TiffWriter(output_path, bigtiff=True) as tiff_out:
            print("Writing pyramid 0",end="\r")
            tiff_out.write(data=out_image, subifds=subifds, resolution=(1e4/pixelsize, 1e4/pixelsize), metadata=metadata, **options)
            for i in range(subifds):
                print(f"Writing pyramid {i+1}",end="\r")
                mag = 2**(i+1)
                tiff_out.write(data=out_image[:,::mag, ::mag], subfiletype=1, resolution=(1e4/mag/pixelsize, 1e4/mag/pixelsize), **options)
            thumbnail = (out_image[0, ::8, ::8]).astype('uint8')
            print(f"Writing thumb",end="\r")
            tiff_out.write(thumbnail, metadata={'Name': 'thumbnail'})