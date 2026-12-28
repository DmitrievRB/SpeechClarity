"""Audio playback abstractions and implementations."""

from speechclarity.audio.backend import AudioBackend, AudioDeviceInfo, validate_stereo_buffer
from speechclarity.audio.fake_backend import FakeAudioBackend, PlayedAudio
from speechclarity.audio.level_ring import BlockFeatureRing, BlockFeatures
from speechclarity.audio.live_stream import (
    FakeLiveStream,
    LiveAudioStream,
    SoundDeviceLiveStream,
    StreamDeviceInfo,
    find_vbcable_input_device,
)
from speechclarity.audio.sounddevice_backend import SoundDeviceBackend

__all__ = [
    "AudioBackend",
    "AudioDeviceInfo",
    "BlockFeatureRing",
    "BlockFeatures",
    "FakeAudioBackend",
    "FakeLiveStream",
    "LiveAudioStream",
    "PlayedAudio",
    "SoundDeviceBackend",
    "SoundDeviceLiveStream",
    "StreamDeviceInfo",
    "find_vbcable_input_device",
    "validate_stereo_buffer",
]
