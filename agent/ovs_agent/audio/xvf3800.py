"""Pure-stdlib Linux USB control client for XMOS XVF3800 / Reachy Mini Audio."""
from __future__ import annotations

import ctypes, glob, logging, math, os, struct, time
from dataclasses import dataclass
from typing import Callable

try:
    import fcntl
except ImportError:  # pragma: no cover - non-Linux
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)
SUPPORTED_XVF3800_IDS: tuple[tuple[str, str], ...] = (("2886", "001a"), ("2886", "001e"), ("38fb", "1001"))

_RESID_VERSION, _CMD_VERSION = 48, 0
_RESID_PP, _CMD_PP_AGCMAXGAIN, _CMD_PP_AGCGAIN = 17, 11, 13
_RESID_AEC, _CMD_AEC_AZIMUTH, _CMD_AEC_SPENERGY = 33, 75, 80
_RESID_DOA_FALLBACK, _CMD_DOA_FALLBACK = 20, 18
_STATUS_OK, _STATUS_RETRY, _AGC_MIN_GAIN, _AGC_MAX_GAIN = 0, 64, 1.0, 64.0


class _UsbdevfsCtrlTransfer(ctypes.Structure):
    _fields_ = [
        ("bRequestType", ctypes.c_uint8), ("bRequest", ctypes.c_uint8),
        ("wValue", ctypes.c_uint16), ("wIndex", ctypes.c_uint16),
        ("wLength", ctypes.c_uint16), ("timeout", ctypes.c_uint32),
        ("data", ctypes.c_void_p),
    ]


_USBDEVFS_CONTROL = (3 << 30) | (ctypes.sizeof(_UsbdevfsCtrlTransfer) << 16) | (ord("U") << 8)
TransportFn = Callable[[int, int, int, int, bytes | int], bytes]


@dataclass(frozen=True)
class Xvf3800DeviceInfo:
    vid: str
    pid: str
    dev_path: str
    label: str


@dataclass(frozen=True)
class DoaSample:
    ts: float
    azimuth_deg: float
    speech_detected: bool
    energy: float = 0.0
    source: str = "aec_azimuth"


def _read_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def discover_xvf3800_usb(
    sys_usb_root: str = "/sys/bus/usb/devices",
    dev_usb_root: str = "/dev/bus/usb",
) -> Xvf3800DeviceInfo | None:
    """Locate a supported XVF3800 USB device node without third-party libs."""
    if not os.path.isdir(sys_usb_root):
        return None
    for entry in sorted(glob.glob(os.path.join(sys_usb_root, "*"))):
        vid = _read_text(os.path.join(entry, "idVendor")).lower()
        pid = _read_text(os.path.join(entry, "idProduct")).lower()
        if (vid, pid) not in SUPPORTED_XVF3800_IDS:
            continue
        bus_s, dev_s = _read_text(os.path.join(entry, "busnum")), _read_text(os.path.join(entry, "devnum"))
        if not (bus_s.isdigit() and dev_s.isdigit()):
            continue
        dev_path = os.path.join(dev_usb_root, f"{int(bus_s):03d}", f"{int(dev_s):03d}")
        if not os.path.exists(dev_path):
            continue
        label = _read_text(os.path.join(entry, "product")) or f"{vid}:{pid}"
        return Xvf3800DeviceInfo(vid=vid, pid=pid, dev_path=dev_path, label=label)
    return None


class Xvf3800Client:
    """Control-transfer client for XVF3800 DOA and AGC registers."""

    def __init__(
        self,
        dev_path: str = "",
        *,
        transport: TransportFn | None = None,
        timeout_ms: int = 500,
        retry_count: int = 10,
        retry_delay_s: float = 0.005,
    ) -> None:
        self.dev_path = str(dev_path)
        self._transport = transport
        self._timeout_ms = int(timeout_ms)
        self._retry_count = max(1, int(retry_count))
        self._retry_delay_s = max(0.0, float(retry_delay_s))
        self._fd: int | None = None
        self._orig_agc_max_gain: float | None = None
        if self._transport is None:
            if fcntl is None:
                raise OSError("USBDEVFS_CONTROL requires Linux fcntl")
            if not self.dev_path:
                raise ValueError("dev_path is required when transport is not injected")
            self._fd = os.open(self.dev_path, os.O_RDWR)

    def _xfer(self, req_type: int, req: int, w_value: int, w_index: int, data_or_len: bytes | int) -> bytes:
        if self._transport is not None:
            return self._transport(req_type, req, w_value, w_index, data_or_len)
        assert fcntl is not None and self._fd is not None
        length = data_or_len if isinstance(data_or_len, int) else len(data_or_len)
        buf = ctypes.create_string_buffer(data_or_len) if isinstance(data_or_len, int) else ctypes.create_string_buffer(data_or_len, length)
        ctrl = _UsbdevfsCtrlTransfer(req_type, req, w_value, w_index, length, self._timeout_ms, ctypes.addressof(buf) if length > 0 else 0)
        fcntl.ioctl(self._fd, _USBDEVFS_CONTROL, ctrl)
        return bytes(buf.raw[:length])

    def read_control(self, resid: int, cmdid: int, payload_len: int) -> bytes | None:
        w_value = 0x80 | (cmdid & 0x7F)
        for attempt in range(self._retry_count):
            try:
                raw = self._xfer(0xC0, 0, w_value, resid, payload_len + 1)
            except OSError:
                return None
            if not raw:
                return None
            if raw[0] == _STATUS_RETRY:
                if attempt + 1 < self._retry_count and self._retry_delay_s > 0:
                    time.sleep(self._retry_delay_s)
                continue
            return raw[1 : 1 + payload_len] if raw[0] == _STATUS_OK and len(raw) >= 1 + payload_len else None
        return None

    def write_control(self, resid: int, cmdid: int, payload: bytes) -> bool:
        try:
            self._xfer(0x40, 0, cmdid & 0x7F, resid, payload)
            return True
        except OSError:
            return False

    def read_version(self) -> tuple[int, int, int] | None:
        raw = self.read_control(_RESID_VERSION, _CMD_VERSION, 3)
        return (int(raw[0]), int(raw[1]), int(raw[2])) if raw is not None and len(raw) >= 3 else None

    def read_doa(self, now: float | None = None) -> DoaSample | None:
        ts = time.monotonic() if now is None else float(now)
        az_raw = self.read_control(_RESID_AEC, _CMD_AEC_AZIMUTH, 16)
        if az_raw is not None:
            az_rad = float(struct.unpack("<4f", az_raw)[3])
            if math.isfinite(az_rad):
                deg = math.degrees(az_rad) % 360.0
                en_raw = self.read_control(_RESID_AEC, _CMD_AEC_SPENERGY, 16)
                energy = max(0.0, float(struct.unpack("<4f", en_raw)[3])) if en_raw is not None and math.isfinite(float(struct.unpack("<4f", en_raw)[3])) else 0.0
                return DoaSample(ts=ts, azimuth_deg=deg, speech_detected=energy > 0.0, energy=energy, source="aec_azimuth")
        fb_raw = self.read_control(_RESID_DOA_FALLBACK, _CMD_DOA_FALLBACK, 4)
        if fb_raw is not None:
            doa_deg, speech = struct.unpack("<HH", fb_raw)
            return DoaSample(ts=ts, azimuth_deg=float(doa_deg % 360), speech_detected=bool(speech != 0), energy=1.0 if speech else 0.0, source="doa_value")
        return None

    def read_agc_max_gain(self) -> float | None:
        raw = self.read_control(_RESID_PP, _CMD_PP_AGCMAXGAIN, 4)
        return float(struct.unpack("<f", raw)[0]) if raw is not None else None

    def set_agc_max_gain(self, max_gain: float) -> bool:
        clamped = max(_AGC_MIN_GAIN, min(_AGC_MAX_GAIN, float(max_gain)))
        if self._orig_agc_max_gain is None:
            self._orig_agc_max_gain = self.read_agc_max_gain()
        ok = self.write_control(_RESID_PP, _CMD_PP_AGCMAXGAIN, struct.pack("<f", clamped))
        cur_raw = self.read_control(_RESID_PP, _CMD_PP_AGCGAIN, 4)
        if cur_raw is not None:
            cur_gain = float(struct.unpack("<f", cur_raw)[0])
            if math.isfinite(cur_gain) and cur_gain > clamped:
                self.write_control(_RESID_PP, _CMD_PP_AGCGAIN, struct.pack("<f", clamped))
        return ok

    def restore_agc_max_gain(self) -> None:
        if self._orig_agc_max_gain is not None:
            orig, self._orig_agc_max_gain = self._orig_agc_max_gain, None
            self.write_control(_RESID_PP, _CMD_PP_AGCMAXGAIN, struct.pack("<f", orig))

    def close(self) -> None:
        try:
            self.restore_agc_max_gain()
        finally:
            if self._fd is not None:
                fd, self._fd = self._fd, None
                try:
                    os.close(fd)
                except OSError:
                    pass


__all__ = ["DoaSample", "SUPPORTED_XVF3800_IDS", "Xvf3800Client", "Xvf3800DeviceInfo", "discover_xvf3800_usb"]
