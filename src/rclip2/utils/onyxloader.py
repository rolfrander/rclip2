import sys
import importlib
import os
import io
import tempfile

from types import ModuleType

def _filter_onnxruntime_stderr(stderr_output: str) -> str:
  filtered_lines = []
  for line in stderr_output.splitlines(True):
    if (
      "[W:onnxruntime" in line
      and "device_discovery.cc" in line
      and "DiscoverDevicesForPlatform" in line
      and "GPU device discovery failed" in line
    ):
      continue
    filtered_lines.append(line)
  return "".join(filtered_lines)


def _flush_stderr() -> None:
  try:
    sys.stderr.flush()
  except (AttributeError, OSError, ValueError):
    pass


def import_onnxruntime() -> ModuleType:
  if sys.platform != "linux" or "onnxruntime" in sys.modules:
    return importlib.import_module("onnxruntime")

  try:
    stderr_fd = sys.stderr.fileno()
  except (AttributeError, io.UnsupportedOperation):
    return importlib.import_module("onnxruntime")

  with tempfile.TemporaryFile(mode="w+b") as stderr_capture:
    saved_stderr_fd = os.dup(stderr_fd)
    try:
      _flush_stderr()
      os.dup2(stderr_capture.fileno(), stderr_fd)
      ort = importlib.import_module("onnxruntime")
    finally:
      _flush_stderr()
      os.dup2(saved_stderr_fd, stderr_fd)
      os.close(saved_stderr_fd)
      _flush_stderr()

    stderr_capture.seek(0)
    filtered_stderr = _filter_onnxruntime_stderr(stderr_capture.read().decode(errors="replace"))

  if filtered_stderr:
    sys.stderr.write(filtered_stderr)
    sys.stderr.flush()

  return ort
