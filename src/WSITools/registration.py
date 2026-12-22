import pyogrio
import numpy as np
import geopandas a gpd
import tempfile
from skimage.transform import rotate
from WSITools.utils import memory, time

@memory
@time
def register(p_image, t_image):
    pyogrio.set_gdal_config_options({"OGR_GEOJSON_MAX_OBJ_SIZE": 0})
    
    with tempfile.NamedTemporaryFile() as ntf:
        out_image = np.memmap(ntf, mode='w+', shape=(p_image.shape[0]+t_image.shape[0], p_image.shape[1], p_image.shape[2]), dtype=np.uint16)

    p_tissue = p_image.tissue_gdf[p_image.tissue_gdf['classification'] == 'tissue'].copy().assign(area = lambda df: df['geometry'].area).sort_values(by='area', ascending=False).head(2).dissolve().assign(classification='proteomics')
    t_tissue = t_image.tissue_gdf[t_image.tissue_gdf['classification'] == 'tissue'].copy().assign(area = lambda df: df['geometry'].area).sort_values(by='area', ascending=False).head(2).dissolve().assign(classification='transcriptomics')

    p_af = p_image.tissue_gdf[p_image.tissue_gdf['classification'] == 'high-AF cell'].copy().assign(area = lambda df: df['geometry'].area).sort_values(by='area', ascending=False).head(5).dissolve().assign(classification='proteomics')
    t_af = t_image.tissue_gdf[t_image.tissue_gdf['classification'] == 'high-AF cell'].copy().assign(area = lambda df: df['geometry'].area).sort_values(by='area', ascending=False).head(5).dissolve().assign(classification='transcriptomics')
    
    #p_rect = p_tissue.minimum_rotated_rectangle()
    #t_rect = t_tissue.minimum_rotated_rectangle()
    
    p_hull = p_tissue.convex_hull
    t_hull = t_tissue.convex_hull
      
    #rect_center = np.squeeze(p_rect.centroid.get_coordinates().to_numpy()-t_rect.centroid.get_coordinates().to_numpy())
    hull_center = np.squeeze(p_hull.centroid.get_coordinates().to_numpy()-t_hull.centroid.get_coordinates().to_numpy())
    af_center = np.squeeze(p_af.centroid.get_coordinates().to_numpy()-t_af.centroid.get_coordinates().to_numpy())
    
    offset = hull_center.copy()
    #print(hull_center, rect_center, af_center)
    
    def translate_image(image, offset, shape):
        image_shifted = np.pad(image, ((0, 0), (0, np.clip(shape[1]-image.shape[1], 0, None)), (0, np.clip(shape[2]-image.shape[2], 0, None))))
        image_shifted = np.roll(image_shifted, shift=(int(np.round(offset[1])), int(np.round(offset[0]))), axis=(1,2))
        image_shifted = image_shifted[:,:shape[1],:shape[2]]
        return image_shifted
    
    def rotate_image(image, center, theta):
        image_shifted = image.copy()
        for c in range(image.shape[0]):
            image_shifted[c,:,:] = rotate(image[c,:,:], theta, center=center, preserve_range=True, order=3)
        return image_shifted
    
    def opt(middle, step_size, p_tissue, t_tissue, middle_val=None, right_val=None, left_val=None, step_digit_threshold=10, step_size_change=2.0):
        origin = t_tissue.centroid.get_coordinates().to_numpy()[0]
        origin = (origin[0], origin[1])
        if right_val == None:
            p_copy = p_tissue.copy()
            t_copy = t_tissue.copy()
            right_val = p_copy.intersection(t_copy.rotate(middle+step_size, origin=origin, use_radians=False)).area.to_numpy()[0]
        if left_val == None:
            p_copy = p_tissue.copy()
            t_copy = t_tissue.copy()
            left_val = p_copy.intersection(t_copy.rotate(middle-step_size, origin=origin, use_radians=False)).area.to_numpy()[0]
        if middle_val == None:
            p_copy = p_tissue.copy()
            t_copy = t_tissue.copy()
            middle_val = p_copy.intersection(t_copy.rotate(middle, origin=origin, use_radians=False)).area.to_numpy()[0]
        #print(right_val-middle_val, left_val-middle_val)
        if (middle_val >= right_val) and (middle_val >= left_val):
            print(middle, step_size, 'middle', end='\r')
            if step_size <= 0.1**step_digit_threshold:
                return middle
            else:
                return opt(middle, step_size/step_size_change, p_tissue, t_tissue, middle_val=middle_val)
        elif (right_val > middle_val) and (right_val >= left_val):
            print(middle, step_size, 'right', end='\r')
            return opt(middle+step_size, step_size, p_tissue, t_tissue,middle_val=right_val, left_val=middle_val)
        elif (left_val > middle_val) and (left_val > right_val):
            print(middle, step_size, 'left', end='\r')
            return opt(middle-step_size,step_size, p_tissue, t_tissue, middle_val=left_val, right_val=middle_val)
        elif (left_val > middle_val) and (right_val > middle_val):
            print(middle, step_size, 'lost', end='\r')
            return opt(middle, step_size*step_size_change, p_tissue, t_tissue, middle_val=middle_val)
    
    t_tissue['geometry'] = t_tissue['geometry'].translate(xoff=int(np.round(offset[0])), yoff=int(np.round(offset[1])))
    t_af['geometry'] = t_af['geometry'].translate(xoff=int(np.round(offset[0])), yoff=int(np.round(offset[1])))
    temp = translate_image(t_image, offset, p_image.shape)
    
    theta = np.round(opt(0, 1, p_tissue, t_tissue), decimals=10)
    print('theta: ', theta)
    origin = t_tissue.centroid.get_coordinates().to_numpy()[0]
    origin = (origin[0], origin[1])
    t_tissue['geometry'] = t_tissue['geometry'].rotate(theta, origin=origin)
    t_af['geometry'] = t_af['geometry'].rotate(theta, origin=origin)
    flipped_origin = (origin[1], origin[0])
    temp = rotate_image(temp, origin, -theta)

    max_area = 0
    offset = (0,0)
    steps = 25
    interval = 2
    for x in range(-steps,steps+1):
        for y in range(-steps,steps+1):
            p_copy = p_af.copy()
            t_copy = t_af.copy()
            area = p_copy.intersection(t_copy.translate(xoff=interval*x, yoff=interval*y)).area.to_numpy()[0]
            if area > max_area:
                max_area = area
                offset = (interval*x,interval*y)
            print(f'{(x+steps)*(2*steps+1)+(y+steps)+1}/{(2*steps+1)**2}', end='\r')
    t_tissue['geometry'] = t_tissue['geometry'].translate(xoff=offset[0], yoff=offset[1])
    t_af['geometry'] = t_af['geometry'].translate(xoff=offset[0], yoff=offset[1])
    temp = translate_image(temp, offset, p_image.shape)
        
    #center[1] = center[1]+(p_image.shape[1]-t_image.shape[1])/2
    #print(center, offset)
    out_image[:,:,:] = np.concatenate((p_image, temp), axis=0)
    SlideImage.save_pyramid(out_image, f"{out_dir}/{p_sample}_merged.ome.tiff", ['prtmx_' + c for c in p_image.channel_names] + ['txmx_' + c for c in t_image.channel_names], p_image.physical_size, p_image.physical_size_unit)
    
    new_gdf = pd.concat([p_tissue, p_af, t_tissue, t_af])
    with gzip.open(f'{out_dir}/{p_sample}_tissues.geojson.gz', "wt", encoding="utf-8") as f:
        f.write(new_gdf.to_json())