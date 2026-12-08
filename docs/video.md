# Video Datasets

`alp-data` supports loading video datasets. The feature is currently in beta.

The `alp-data` video library includes utilities for:
- Video I/O (e.g. reading a video from an existing dataset)
- Sampling clips or frames from a longer video
- Modification of a dataset at load time through video transforms

All video datasets can be loaded through a PyTorch dataloader.

!!! important
    All video decoding tooling in `alp-data` depends on `torch` and `torchcodec`, which are not included in the default `alp-data` install. To include these packages, run `uv sync --group torch` after your `alp-data` install.

## Read video

Whether a video is stored locally or on a remote filesystem like Google Cloud Storage, it is read the same way, through `read_video` methods that decode only the requested frames. 

Videos are read according to a `seek_mode` which determines how the video decoder is instantiated: “approximate” seeks to frames based on the average fps info in the video metadata, which is faster but doesn’t always decode the correct frame. The `seek_mode` falls back to “exact”, which gets the exact frame requested, for cases when the video header is unreliable.

Videos may be decoded on GPU for speed by setting the `device` arg. Video frames always land on the host CPU as uint8 NumPy arrays.

```python
from alp_data.io import read_video

video_path = "gs://esp-ci-cd-tests/esp-data-tests/video-samples/video.mp4"
clip = read_video(video_path, start_time=1.0, end_time=1.5, fps=10)
clip.shape  # (N, C, H, W), np.uint8
```

::: alp_data.io.read_video
    handler: python
        options:
            show_root_heading: true
            show_source: true

### Read only certain frames

```python
from alp_data.io import read_video_at_frames

video_path = "gs://esp-ci-cd-tests/esp-data-tests/video-samples/video.mp4"
frames = read_video_at_frames(video_path, start_frame=0, end_frame=32, stride=4)
frames.shape  # (8, C, H, W), np.uint8
```

::: alp_data.io.read_video_at_frames
    handler: python
    options:
        show_root_heading: true
        show_source: true

## Get info about a video file before reading

You can read the metadata in the video header without downloading the video by using `get_video_info`.

```python
from alp_data.io import get_video_info

video_path = "gs://esp-ci-cd-tests/esp-data-tests/video-samples/video.mp4"
info = get_video_info(video_path)
# ['duration', 'height', 'width', 'num_frames', 'average_fps', 'codec', 'pixel_format']
```

## How is a video dataset defined?

A video dataset is an ALP Dataset that:
- Includes methods from `VideoDatasetMixin` that define common functionality and prepare the backend for any downstream clip or frame sampling that the user might do.
- Takes a `frames_per_second` argument at dataset instantiation to decode all videos at that frame rate.
- Works with video-specific transforms to sample individual frames or clips from larger videos during dataset iteration.

Otherwise, video datasets function exactly like ALP Datasets.

!!! warning
    Video datasets currently don't support streaming mode (fetching individual rows of the dataset as they are called) since the sampling transforms require eager access to the data backend.

[Back to Top](#videodatasets)

## How to load a video dataset

Video dataset loading works exactly like loading any ALP Dataset. As with other ALP Datasets, you may load using direct Python, a configuration, or with a config YAML file.

By default, one sample from a video dataset returns the entire video decoded at its native frame rate, along with all annotation metadata. 

### Declaring a video dataset
Video datasets instantiated with the `frames_per_second` argument decode all videos at that frame rate. Video-only datasets do not accept the `sample_rate` argument which is used in other datasets to resample audio.

```python
from alp_data.datasets import MammAlps

# Create a dataset instance
dataset = MammAlps(
    split="benchmark-1-train",
    frames_per_second=5
)

# Access data
sample = dataset[0]  # Get first sample
print(len(dataset))  # Get dataset size
```

### Custom video datasets
TODO: write something about the necessary columns here (for frame sampling / to pass video table validation)

!!! remark
    Resampling to a new frame rate is done by setting an integer stride between frames to decode. Thus, the video can't be read at a higher frame rate than its native frame rate: setting `frames_per_second > native_fps` makes `frames_per_second` fall back to `native_fps`. This is in contrast to `read_video`, which directly uses torchcodec's native video decoding functionality, so it *does* support requesting fps higher than the video's native fps (and simply decodes duplicate frames to reach that higher frame rate).

!!! remark
    Resampling to a new frame rate is done by setting an integer stride between frames to decode. This works exactly if the requested frame rate evenly divides the native frame rate of the video, but otherwise the true frame rate of the decoded video will be slightly off. For example, setting `frames_per_second=7` on a natively 30 fps video results in a stride of 4 between frames, so the decoded video's frame rate is 7.5 fps. When the resulting frame rate misses the requested frame rate by more than 1%, a warning is logged but decoding proceeds normally.

[Back to Top](#videodatasets)

## Frame sampling using transforms

Video datasets are built so each row of the data backend corresponds to one video. Thus, sampling from the dataset is done video by video, and the decoded frames span the video, at frame rate `frames_per_second` (or the native frame rate, if the user provided no fps argument at dataset creation).

You might want instead to sample from a dataset of **shorter clips or single images** drawn from the original, full videos. To do this, we provide video-specific transforms which modify a copy of the data backend so each row corresponds to a clip.

Like other `alp-data` transforms, these transforms are applied at/after dataset initialization to modify that dataset instance's `self._data` so its videos are sampled differently. 

### SplitClip transform

The `SplitClip` transform is used for *regular* sampling: sampling clips of a **fixed number of frames** from a video, or sampling clips of a **fixed duration** from a video. The `SplitClip` transform handles both ways depending on which of `clip_length` or `clip_duration` was provided as an argument.

```python
from alp_data import DatasetConfig
from alp_data.datasets import MammAlps

cfg = DatasetConfig(
    dataset_name="mammalps",
    split="benchmark-1-val",
    frames_per_second=5,            # native fps is 30, so frame_stride = 6
    transformations=[{"type": "split_clip", "clip_length": 16}],
)
ds, meta = MammAlps.from_config(cfg)

item = ds[0]
item["video"].shape                       # torch.Size([16, 3, 256, 256])
item["start_frame"], item["end_frame"]    # (0, 96): 16 frames at stride 6
item["frame_stride"], item["sampled_fps"] # (6, 5.0)
```

!!! note
    To turn the video dataset into an image dataset, just set `clip_length=1`.

::: alp_data.transforms.SplitClip
    handler: python
    options:
        show_root_heading: true
        show_source: true

[Back to Top](#videodatasets)
