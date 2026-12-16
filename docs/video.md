# Video Datasets

`alp-data` supports loading video datasets. The feature is currently in beta.

The `alp-data` video library includes utilities for:
- Video I/O (e.g. reading a video from an existing dataset)
- Sampling clips or frames from a longer video
- Modification of a dataset at load time through video transforms

All video datasets can be loaded through a PyTorch dataloader.

!!! important
    All video decoding tooling in `alp-data` depends on `torch` and `torchcodec`, which are not included in the default `alp-data` install. To include these packages (only needed if you plan to call a video function), run `uv sync --group torch` after your `alp-data` install.

This page covers how to:

1. [Read video](#read-video) from a local or remote file, either [a time range](#read-video) or [specific frames](#read-only-certain-frames)
2. [Get video metadata](#get-info-about-a-video-file-before-reading) such as duration, resolution, and frame rate
3. [Load a video dataset](#how-to-load-a-video-dataset) at a chosen frame rate
4. [Write your own](#custom-video-datasets) custom dataset
5. [Sample clips or single frames](#frame-sampling-using-transforms) from longer videos using transforms
6. [Batch video samples](#using-a-pytorch-dataloader) with a PyTorch `DataLoader`

## Read video

Whether a video is stored locally or on a remote filesystem like Google Cloud Storage, it is read the same way, through `read_video` methods that decode only the requested frames. 

Videos may be decoded on GPU for speed by setting the `device` arg. Video frames always land on the host CPU as uint8 NumPy arrays.

```python
from alp_data.io import read_video

video_path = "gs://esp-ci-cd-tests/esp-data-tests/video-samples/video.mp4"
clip = read_video(video_path, start_time=1.0, end_time=1.5, fps=10)
clip.shape  # (N, C, H, W), np.uint8
```

```python
# Whole video at native fps
video = read_video(video_path)

# From 1.0 s to the end of the video, at 5 fps
tail = read_video(video_path, start_time=1.0, fps=5)

# Force exact seeking; decode on GPU
clip = read_video(video_path, start_time=1.0, end_time=1.5, seek_mode="exact", device="cuda")
```

!!! note "Which `seek_mode` should I use?"
    Videos are read according to a `seek_mode` which determines how the video decoder is instantiated: “approximate” seeks to a frame index by mapping the index to a timestamp using the frame count and average fps in the video header, which usually returns the correct result. But if the video has variable frame rate, this mapping is wrong, so `alp-data` falls back to `"exact"` seeking if:

    - the video's header has no frame count (e.g. MKV / WebM)
    - the video container is AVI, whose headers can misreport the frame count of variable frame rate video
    - the header's frame count disagrees with `duration * average_fps` by more than one frame, which indicates a variable frame rate.

    `"exact"` scans the whole video before decoding, which means downloading the whole file for a remote video. It is slower to open but always returns the requested frames.

::: alp_data.io.read_video
    handler: python
    options:
        show_root_heading: true
        show_source: true

### Read only certain frames

You can read selected frames instead of a time range by passing `start_frame`, `end_frame`, and `stride` into `read_video_at_frames`.

```python
from alp_data.io import read_video_at_frames

video_path = "gs://esp-ci-cd-tests/esp-data-tests/video-samples/video.mp4"
frames = read_video_at_frames(video_path, start_frame=0, end_frame=32, stride=4)
frames.shape  # (8, C, H, W), np.uint8
```

To read an arbitrary set of frames, pass `custom_frame_indices` instead. `custom_frame_indices` cannot be combined with `start_frame`, `end_frame` or `stride`.

```python
frames = read_video_at_frames(video_path, custom_frame_indices=[0, 30, -1])
frames.shape  # (3, C, H, W), np.uint8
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

!!! note
    `get_video_info` takes the same `seek_mode` argument as the read functions. If `seek_mode` [falls back from `"approximate"` to `"exact"`](#read-video), the whole video is scanned, which, for a remote video, means the whole file gets downloaded.

::: alp_data.io.video_utils.get_video_info
    handler: python
    options:
        show_root_heading: true
        show_source: true

[Back to Top](#video-datasets)

## How is a video dataset defined?

A video dataset is an ALP Dataset that:
- Includes methods from `VideoDatasetMixin` that define common functionality and validate/prepare the backend for any downstream clip or frame sampling that the user might do.
- Takes a `frames_per_second` argument at dataset instantiation to decode all videos at that frame rate.
- Works with video-specific transforms to sample individual frames or clips from larger videos during dataset iteration.

Otherwise, video datasets function exactly like ALP Datasets.

!!! warning
    Video datasets currently don't support streaming mode (fetching individual rows of the dataset as they are called) since the sampling transforms require eager access to the data backend.

### Required columns of a video table

Each row of a video dataset's table describes **one range of frames to decode** from one video file. At first, each row corresponds to one video. You may cut the video into clips at dataset instantiation using [sampling transforms](#frame-sampling-using-transforms). For compatibility with the sampling transforms, a video table must have these columns:

| Column | Type | Description |
|--------|------|-------------|
| `video_path` | `str` | Path to the video file |
| `start_frame` | `int` | First native frame of the range, inclusive |
| `end_frame` | `int` | Last native frame of the range, exclusive |
| `native_fps` | `float` | Native frame rate of the video |
| `frame_stride` | `int` | Step size between decoded frames |
| `sampled_fps` | `float` | Frame rate of the decoded video, `native_fps / frame_stride` |

A row is decoded by the dataset by doing `read_video_at_frames(data_root / video_path, start_frame=start_frame, end_frame=end_frame, stride=frame_stride)`.

All frame indices are in **native** frames, whatever the `frames_per_second`. Setting `frames_per_second` only rewrites `frame_stride` and `sampled_fps`. Transforms only change `start_frame` and `end_frame`.

[Back to Top](#video-datasets)

## How to load a video dataset

Video dataset loading works exactly like loading any ALP Dataset. As with other ALP Datasets, you may load using direct Python, a configuration, or with a config YAML file.

By default, one sample from a video dataset returns the entire video decoded at its native frame rate, along with all annotation metadata. 

### Declaring a video dataset
Video datasets can be declared the same way as other ALP Datasets: through direct Python, from a DatasetConfig, or from a config YAML file. Instead of `sample_rate`, they take the `frames_per_second` argument to decode all videos at that frame rate. 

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

sample["video"].shape, sample["video"].dtype  # (num_frames, 3, H, W), uint8 NumPy array
sample["frame_stride"], sample["sampled_fps"]  # (6, 5.0) for a 30 fps video
```

The same dataset can be loaded from a config:

```python
from alp_data import DatasetConfig
from alp_data.datasets import MammAlps

config = DatasetConfig(
    dataset_name="mammalps",
    split="benchmark-1-train",
    frames_per_second=5,
)
dataset, _ = MammAlps.from_config(config)
```

Or from a config YAML file:

```yaml
dataset:
  dataset_name: mammalps
  split: benchmark-1-train
  frames_per_second: 5
  output_take_and_give:
    video: video
    species: label
```

### Custom video datasets
To write your own video dataset, subclass both `VideoDatasetMixin` and `Dataset`. The mixin provides most basic methods; you only need to write `__init__`, `_load`, `_process`, and `from_config`.

Your split tables must have the [required video columns](#required-columns-of-a-video-table), with pre-filled values `frame_stride = 1` and `sampled_fps = native_fps` (corresponding to each video being read at its native frame rate). 

!!! tip
    In `_load`, first pass the loaded table through `self._prepare_video_table`. It runs `validate_video_table`, then overwrites `frame_stride` and `sampled_fps` to match the user's given `frames_per_second` if necessary.

See [Using Your Own Dataset](datasets-custom.md) for the general steps that apply to every ALP Dataset, such as the `DatasetInfo` fields and registration. [`MammAlps`](https://github.com/earthspecies/alp-data/blob/main/alp_data/datasets/mammalps.py) is a complete example of a video dataset.

!!! remark
    Resampling to a new frame rate is done by setting an integer stride between frames to decode. Thus, the video can't be read at a higher frame rate than its native frame rate: setting `frames_per_second > native_fps` makes `frames_per_second` fall back to `native_fps`. This is in contrast to `read_video`, which directly uses torchcodec's native video decoding functionality, so it *does* support requesting fps higher than the video's native fps (and simply decodes duplicate frames to reach that higher frame rate).

!!! remark
    Resampling to a new frame rate is done by setting an integer stride between frames to decode. This works exactly if the requested frame rate evenly divides the native frame rate of the video, but otherwise the true frame rate of the decoded video will be slightly off. For example, setting `frames_per_second=7` on a natively 30 fps video results in a stride of 4 between frames, so the decoded video's frame rate is 7.5 fps. When the resulting frame rate misses the requested frame rate by more than 1%, a warning is logged but decoding proceeds normally.

The stride for each video is `max(1, round(native_fps / frames_per_second))`, and the frame rate of the final, decoded video is stored per row in `sampled_fps`.

[Back to Top](#video-datasets)

## Frame sampling using transforms

Video datasets are built so each row of the data backend corresponds to one video. Thus, sampling from the dataset is done video by video, and the decoded frames span the video, at frame rate `frames_per_second` (or the native frame rate, if the user provided no fps argument at dataset creation).

You might want instead to sample from a dataset of **shorter clips or single images** drawn from the original, full videos. To do this, we provide video-specific transforms which modify a copy of the data backend so each row corresponds to a clip.

Like other `alp-data` [transforms](transforms.md), these transforms are applied at/after dataset initialization to modify that dataset instance's `self._data` so its videos are sampled differently. 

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
item["video"].shape                       # (16, 3, 256, 256), np.uint8
item["start_frame"], item["end_frame"]    # (0, 96): 16 frames at stride 6
item["frame_stride"], item["sampled_fps"] # (6, 5.0)
```

!!! note
    To turn the video dataset into an image dataset, you can set `clip_length=1`.

See the [`SplitClip` transform](transforms.md#splitclip-transform) docs for all its options.

`SplitClip` reads each row's current `start_frame`, `end_frame`, and `frame_stride`, and produces rows with new start and end frames to satisfy the requested clip length or duration. Every other column copies its values from the original video's row. 

`SplitClip` can be applied in sequence with other transforms. Keep in mind that transforms following `SplitClip` see the backend table *after* it has been cut into clips, so sampling transforms like [`Subsample`](transforms.md#subsample-transform) will count clips, not full videos.

### Custom frame sampling

`SplitClip` is a wrapper around the [`ExpandByFunction`](transforms.md#expandbyfunction-transform) transform, which maps the original dataset's rows to new rows according to a **row method**. So if you want to clip videos with a different, custom method, you can write a row method for direct use in `ExpandByFunction`. 

For example, to cut each video in half:

```python
from alp_data import DatasetConfig
from alp_data.datasets import MammAlps
from alp_data.transforms import register_row_method


@register_row_method
def split_in_half(row: dict) -> list[dict]:
    start, end = int(row["start_frame"]), int(row["end_frame"])
    if end - start < 2:
        return []  # too short to halve: drop the row
    mid = (start + end) // 2
    return [
        {"start_frame": start, "end_frame": mid},
        {"start_frame": mid, "end_frame": end},
    ]


cfg = DatasetConfig(
    dataset_name="mammalps",
    split="benchmark-1-val",
    transformations=[{"type": "expand_by_function", "method": "split_in_half"}],
)
halves, meta = MammAlps.from_config(cfg)

meta                                       # {'expand_by_function': {'n_in': 686, 'n_out': 1368, 'n_dropped': 2}}
halves[0]["start_frame"], halves[0]["end_frame"]   # (0, 69)
halves[1]["start_frame"], halves[1]["end_frame"]   # (69, 138)
```

[Back to Top](#video-datasets)

## Using a PyTorch DataLoader

Video datasets can be wrapped in a PyTorch `DataLoader` like any other ALP Dataset. The default collate function turns each sample's `video` array into a `torch.Tensor` and stacks them into a batch:

```python
from torch.utils.data import DataLoader

loader = DataLoader(
    ds,  # the SplitClip(clip_length=16) dataset from above
    batch_size=4,
)
batch = next(iter(loader))
batch["video"].shape  # torch.Size([4, 16, 3, 256, 256]), torch.uint8
```

!!! warning "Whole videos can't be batched with the default collate"
    Videos usually have different numbers of frames. The default collate can't stack arrays of different shapes, so loading more than one whole video in a batch fails. Either cut the videos into clips of a fixed number of frames with [`SplitClip(clip_length=...)`](transforms.md#splitclip-transform) first, or pass your own `collate_fn` (e.g. one that pads each video to the maximum sequence length in the batch).

[Back to Top](#video-datasets)
