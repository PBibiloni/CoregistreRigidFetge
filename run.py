import os
from datetime import datetime
import itertools
import random
from pathlib import Path

import pandas as pd
from scipy.optimize import minimize

from src import dataset, utils, transformation, ai
from src.metrics import loss_function_for_optimizer, metric_to_compare_two_regions


BASE_PATH = Path(__file__).parent
DATASET_PATH = BASE_PATH / "data"
RESULTS_PATH = BASE_PATH / "results" / datetime.now().strftime("%Y.%m.%d_%H.%M.%S")

os.makedirs(RESULTS_PATH, exist_ok=True)

if __name__ == "__main__":
    dataset = dataset.load_dataset(DATASET_PATH)

    # Visualize k samples:
    for sample in dataset:  # for sample in random.sample(dataset, k=5):
        ct_info = sample["list_ct_paths"][0]
        dcm_slices, ct = utils.load_ct(ct_info)
        dcm_seg, mask_loaded = utils.load_segmentation(sample["segmentation_path"])
        mask_estimated = ai.liver_segmentation(ct, mask_loaded)

        spatial_resolution = utils.get_spatial_resolution(dcm_slices[0])
        utils.visualize(
            ct, mask_loaded,
            spatial_resolution=spatial_resolution,
            mask_color_rgb=(0, 1, 0),
            path_to_save=RESULTS_PATH / ('Visualize_' + sample["name"] + '_loaded.jpg')
        )

    # Make predictions
    results_optimization = []
    for sample in dataset:
        all_ct_paths = sample["list_ct_paths"]
        pairs_ct_paths = list(itertools.combinations(all_ct_paths, 2))
        dicomseg, mask_loaded = utils.load_segmentation(sample["segmentation_path"])

        for ct1_path, ct2_path in pairs_ct_paths:
            dcm_slices_1, ct1 = utils.load_ct(ct1_path)
            dcm_slices_2, ct2 = utils.load_ct(ct2_path)

            mask_estimation_1 = ai.liver_segmentation(ct1, mask_loaded)
            mask_estimation_2 = ai.liver_segmentation(ct2, mask_loaded)

            # Visualization:
            spatial_resolution = utils.get_spatial_resolution(dcm_slices_1[0])
            utils.visualize(
                ct1, mask_estimation_1,
                mask_color_rgb=(0, 0, 1), spatial_resolution=spatial_resolution)
            utils.visualize(
                ct2, mask_estimation_2,
                mask_color_rgb=(0, 0, 1), spatial_resolution=spatial_resolution)

            # Optimization:
            def function_to_minimize(parameters):
                mask1 = mask_estimation_1
                mask2 = transformation.transform_region(mask=mask_estimation_2, parameters=parameters)
                loss = loss_function_for_optimizer(mask1, mask2)
                return loss

            opt_result = minimize(fun=function_to_minimize, x0=None, method=None, bounds=None)

            transform_parameters_optimized = opt_result.x
            loss_optimized = opt_result.fun

            seg2_optimized = transformation.transform_region(mask_estimation_2, transform_parameters_optimized)

            metric = metric_to_compare_two_regions(mask1=mask_estimation_1, mask2=seg2_optimized)
            results_optimization.append({
                "sample": sample["name"],
                "ct1_path": str(ct1_path),
                "ct2_path": str(ct2_path),
                "transform_parameters": transform_parameters_optimized,
                "loss_optimized": loss_optimized,
                "metric": metric,
            })


    pd.DataFrame(results_optimization).to_csv(RESULTS_PATH / "results_optimization.csv")






