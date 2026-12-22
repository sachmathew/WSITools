import tempfile
import numpy as np
import matplotlib.pyplot as plt
from skimage.morphology import disk, remove_small_holes
import geopandas as gpd
from rasterio.features import shapes
from shapely import prepare, contains, bounds, within, overlaps
from shapely.geometry import shape
from WSITools.utils import memory, time

@memory
@time
def get_artifact_mask(mif_image, max_intensity=60000, window=32, b=1, k=1.01, s=1.5, offset=10, bg_threshold=300, bg_area_threshold=4096, artifact_area_threshold=38, cell_area_threshold=9, check_nuclei=True):
    def sparsify(image, arr, threshold):
        #perhaps pass histogram of image so there is no need for count_nonzero
        a = []
        if len(arr) > 0:
            a_sub = [arr[0]]
            for i in range(1, len(arr)):
                print(np.count_nonzero(image >= arr[i-1])/np.count_nonzero(image >= arr[i]))
                if np.count_nonzero(image >= arr[i-1]) >= threshold*np.count_nonzero(image >= arr[i]):
                    a += [np.median(a_sub)]
                    a_sub = []
                a_sub += [arr[i]]
            if len(a_sub)>0:
                a += [np.median(a_sub)]
        return np.asarray(a)

    def windowed_mean(arr, w):
        temp = arr.copy()
        for i in range(len(arr)):
            temp[i]=np.mean(arr[np.clip(i-w//2, 0, len(arr)-1):np.clip(i+w//2, 0, len(arr)-1)])
        return temp

    images = [mif_image.af_channel, mif_image.nuclei_channel]
    with tempfile.NamedTemporaryFile() as ntf:
        af_mask = np.memmap(ntf, mode='w+', shape=images[0].shape, dtype=np.uint8)
    with tempfile.NamedTemporaryFile() as ntf:
        nuclei_mask = np.memmap(ntf, mode='w+', shape=images[1].shape, dtype=np.uint8)
    masks = [af_mask, nuclei_mask]
    thresholds = [None, None]
    area_transitions = [2, 1]

    for iteration, image in enumerate(images):
        if not check_nuclei and iteration == 1:
            break
        bins = np.concatenate((np.asarray([b*((k**i)-1)/np.log(k) for i in range(int(np.round(np.log(np.log(k)*np.max(image)/b + 1)/np.log(k))))]), [np.max(image)]))
        end_index = np.argmax(bins>=max_intensity)
            
        hist = windowed_mean(np.log(np.histogram(image, bins=bins)[0]+1), window)
        diff = windowed_mean(10*np.diff(hist), window)
        diff2 = windowed_mean(10*np.diff(diff), window)
        diff2 = windowed_mean(10*np.diff(diff2), window)

        #threshold
        thresholds1 = np.asarray([bins[np.clip(i-1, 0 , None)] for i in range(end_index) if (np.sign(diff[i+1])-np.sign(diff[i])) > 1])
        med = iteration
        for i in range(1, len(thresholds1)):
            print(i, np.count_nonzero(images[iteration][images[iteration]>bg_threshold] >= thresholds1[i-1]), np.count_nonzero(images[iteration] >= thresholds1[i]), mif_image.shape[1]*mif_image.shape[2])
            if np.count_nonzero(images[iteration][images[iteration]>bg_threshold] >= thresholds1[i-1]) <= s*np.count_nonzero(images[iteration] >= thresholds1[i]):
                med = i if iteration == 0 else i+1
            else:
                break
        thresholds2 = np.asarray([bins[np.clip(i-offset, 0 , None)] for i in range(end_index) if (-np.sign(diff2[i+1])+np.sign(diff2[i])) > 1])
        thresholds[iteration] = sparsify(images[iteration], np.concatenate(([thresholds1[med]], thresholds2[thresholds2>thresholds1[med]])), s)
        for i in range(len(thresholds[iteration])):
            masks[iteration][images[iteration] >= thresholds[iteration][i]] = i+1
        masks[iteration].flush()

        #plot
        start_index = np.argmax(bins>=thresholds[iteration][0])
        fig, ax1 = plt.subplots()
        ax2 = ax1.twinx()
        ax1.stairs(hist[range(start_index, end_index)], bins[range(start_index, end_index+1)], color='red', label='hist')
        ax2.stairs(diff[range(start_index, end_index)], bins[range(start_index, end_index+1)], color='blue', label='diff')
        ax2.axhline(y=0, linestyle='-')
        ax2.stairs(diff2[range(start_index, end_index)], bins[range(start_index, end_index+1)], color='green', label='diff2')
        for i in range(len(thresholds1)):
            if thresholds1[i]>bins[start_index]:
                plt.axvline(x = thresholds1[i], color = 'red')
        for i in range(len(thresholds[iteration])):
            plt.axvline(x = thresholds[iteration][i], color = 'black')
        plt.show()
        
    #cleanup masks
    m = np.min(af_mask[af_mask>0])
    if check_nuclei:
        nuclei_mask[:,:] = np.where(remove_small_holes(nuclei_mask>0, area_threshold=cell_area_threshold)>nuclei_mask, 1, nuclei_mask)
        nuclei_mask[:,:] = np.where(remove_small_holes(nuclei_mask>1, area_threshold=cell_area_threshold)>nuclei_mask, 2, nuclei_mask)
        af_mask[:,:] = np.where((nuclei_mask >= 1)>af_mask, m, af_mask)
    af_mask[:,:] = np.where(remove_small_holes(af_mask>0, area_threshold=bg_area_threshold)>af_mask, m, af_mask)
    if check_nuclei:
        af_mask[:,:] = np.where(np.logical_and(af_mask>1, nuclei_mask>0), 3, af_mask)
        af_mask[:,:] = np.where(np.logical_and(af_mask>1, nuclei_mask>1), 4, af_mask)
    for i in range(len(images)):
        if not check_nuclei and i == 1:
            break
        for threshold in range(np.max(masks[i]), 0, -1):
            area_threshold = artifact_area_threshold if threshold > area_transitions[i] else cell_area_threshold
            temp = masks[i]<threshold
            masks[i][:,:] = np.where(remove_small_holes(temp, area_threshold=area_threshold)>temp, threshold-1, masks[i])
            temp = masks[i]>=threshold
            masks[i][:,:] = np.where(remove_small_holes(temp, area_threshold=cell_area_threshold)>temp, threshold, masks[i])
        masks[i].flush()

    categories=["tissue", "high-AF cell", "ambiguous", "debris"]
    features = []
    for threshold in range(np.max(masks[0])):
        for geom, value in shapes(((masks[0]>threshold)*threshold).astype(np.uint8), mask=(masks[0]>threshold)):
            features.append({
                "type": "Feature",
                "geometry": geom,
                "properties": {
                    "objectType": "detection",
                    "classification": categories[int(np.clip(value, 0, len(categories)-1))]
                }
            })
    gdf = gpd.GeoDataFrame.from_features(features)

    gdf['classification'] = np.where(gdf['classification'] == 'debris', 'old_debris', gdf['classification'])
        
    count=0
    total = len(gdf.index[gdf['classification']=='old_debris'].tolist())
    for i, geom, _, _ in gdf[gdf['classification'] == 'old_debris'].itertuples(name=None):
        count+=1
        print(f'{count}/{total}', end='\r')
        d = shape(geom)
        dx0, dy0, dx1, dy1 = bounds(d)
        local_gdf = gdf.cx[dx0:dx1, dy0:dy1]
        ambiguous_indices = local_gdf.index[local_gdf['classification']=='ambiguous'].tolist()
        for j in ambiguous_indices:
            a = shape(local_gdf.loc[j]['geometry'])
            if within(d, a):
                gdf.at[j, 'classification'] = 'debris'
    gdf = gdf[(gdf['classification'] != 'ambiguous') & (gdf['classification'] != 'old_debris')]
    gdf['geometry'] = gdf['geometry'].scale(mif_image.scale, mif_image.scale, origin=(0, 0))
    return gdf

def segment_debris_in_adata(adata, debris_gdf):
    categories = ['Other', 'ROI_high_AF', 'ROI_debris']
    regions_to_exclude = debris_gdf.loc[(gdf['classification'] == 'debris') | (gdf['classification'] == 'high-AF cell')]
    for i, x, y in adata.obs[['X_centroid', 'Y_centroid']].itertuples(name=None):
        print(f'{i}/{len(adata.obs)}', end='\r')
        adata.obs.at[i, 'ROI_threshold_exclude'] = categories[np.clip(len(regions_to_exclude.cx[x,y]), 0, 2)]