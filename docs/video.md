# Video Datasets

`alp-data` supports loading video datasets. The feature is currently in beta.

The `alp-data` video library includes utilities for:
- Video I/O (e.g. reading a video from an existing dataset)
- Sampling clips or frames from a longer video
- Modification of a dataset at load time through video transforms

All video datasets can be loaded through a PyTorch dataloader.

!!! important
    All video decoding tooling in `alp-data` depends on `torch` and `torchcodec`, which are not included in the default `alp-data` install. To include these packages, run `uv sync --group torch` after your `alp-data` install.

## Reading a Video

[Back to Top](#videodatasets)

## How is a Video Dataset Defined?

A video dataset is an ALP Dataset that also:
- Includes methods from `VideoDatasetMixin` that ... and prepare the backend for any downstream clip or frame sampling that the user might do.

Otherwise, video datasets function exactly like ALP Datasets.

[Back to Top](#videodatasets)

## Loading a Dataset

[Back to Top](#videodatasets)

## Frame Sampling

[Back to Top](#videodatasets)
