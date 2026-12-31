"""Audio playback abstractions and implementations."""

from speechclarity.audio.backend import AudioBackend, AudioDeviceInfo, validate_stereo_buffer
from speechclarity.audio.devices import (
    StreamDeviceInfo,
    find_vbcable_input_device,
    list_physical_output_devices,
)
from speechclarity.audio.fake_backend import FakeAudioBackend, PlayedAudio
from speechclarity.audio.fake_live_stream import FakeLiveStream
from speechclarity.audio.level_ring import BlockFeatureRing, BlockFeatures
from speechclarity.audio.live_stream import LiveAudioStream, SoundDeviceLiveStream
from speechclarity.audio.sounddevice_backend import SoundDeviceBackend
from speechclarity.audio.windows_audio import (
    AudioEndpointInfo,
    CoreAudioRouter,
    FakeWindowsAudioRouter,
    WindowsAudioRouter,
)

__all__ = [
    "AudioBackend",
    "AudioDeviceInfo",
    "AudioEndpointInfo",
    "BlockFeatureRing",
    "BlockFeatures",
    "CoreAudioRouter",
    "FakeAudioBackend",
    "FakeLiveStream",
    "FakeWindowsAudioRouter",
    "LiveAudioStream",
    "PlayedAudio",
    "SoundDeviceBackend",
    "SoundDeviceLiveStream",
    "StreamDeviceInfo",
    "WindowsAudioRouter",
    "find_vbcable_input_device",
    "list_physical_output_devices",
    "validate_stereo_buffer",
]
