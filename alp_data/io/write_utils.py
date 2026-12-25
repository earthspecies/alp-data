import yaml

from alp_data.io.filesystem import filesystem_from_path
from alp_data.io.paths import AnyPathT, PureHTTPPath, PureHTTPSPath, anypath


def write_yaml(path: str | AnyPathT, data: object) -> None:
    """Write a single UTF-8 YAML document using PyYAML's safe dumper.

    Parameters
    ----------
    path : str or AnyPathT
        Local, GCS, or R2 destination. An existing file or object is replaced.
        For a local file, the parent directory must already exist.
    data : object
        YAML-compatible data, such as dicts with scalar keys, lists, and scalars.
        Empty dicts and lists and nested None values are supported.
        Non-ASCII characters are escaped and restored by `read_yaml`.

    Raises
    ------
    ValueError
        If data is None at the top level, which `read_yaml` treats as empty.
    NotImplementedError
        If path is an HTTP(S) URL. These endpoints are read-only in `alp_data`.
    FileNotFoundError
        If the parent directory of a local destination does not exist.
    yaml.representer.RepresenterError
        If the safe dumper cannot represent a value. The destination is opened
        only after serialization succeeds.
    """  # noqa: DOC502 - errors from yaml.safe_dump and filesystem.open propagate
    path = anypath(path)
    if isinstance(path, (PureHTTPPath, PureHTTPSPath)):
        raise NotImplementedError(f"Cannot write YAML over HTTP(S): {path}")
    if data is None:
        raise ValueError("Cannot write an empty YAML document (top-level None)")

    document = yaml.safe_dump(data, sort_keys=False)
    with filesystem_from_path(path).open(str(path), "wt", encoding="utf-8") as file:
        file.write(document)
