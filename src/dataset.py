def load_dataset(dataset_path):


    # TODO: Iterate over all samples.
    all_samples = [
        {
            'name': "HCC_012",
            'list_ct_paths': [
                {
                    "path": dataset_path / "HCC_012" / "01-05-2001-NA-CAP LIVER-11550" / "5.000000-Recon 2 LIVER 3 PHASE CAP-92923",
                    "acquisition_number": None,
                },
                {
                    "path": dataset_path / "HCC_012" / "01-05-2001-NA-CAP LIVER-11550" / "6.000000-Recon 3 LIVER 3 PHASE CAP-75566",
                    "acquisition_number": 2,
                },
            ],
            'segmentation_path': dataset_path / "HCC_012" / "01-05-2001-NA-CAP LIVER-11550" / "300.000000-Segmentation-24654" / "1-1.dcm",
        },
    ]

    return all_samples

