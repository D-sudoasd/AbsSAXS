"""Scientific, I/O, header/instrument, sector geometry, preflight, discovery, and profile helpers."""

from __future__ import annotations

from types import SimpleNamespace
import datetime
import hashlib
import io
import json
import math
import re

import numpy as np
import pandas as pd

from saxsabs.core._atomic import atomic_write_bytes
from saxsabs.core._engine_io import sanitize_header_comment_text

from . import _runtime as _rt
from ._runtime import (
    DEFAULT_STANDARD_THICKNESS_MM,
    FLOAT_PATTERN,
    HC_KEV_A,
    MAX_OUTPUT_STEM_LENGTH,
    MONITOR_NORM_MODES,
    OUTPUT_FORMAT_TOKENS,
    WORKBENCH_FORMULA_VERSION,
    logger,
)


class WorkbenchScientificHelpersMixin:
    def split_path_list(self, raw):
        if raw is None:
            return []
        s = str(raw).strip()
        if not s:
            return []

        tokens = [t.strip().strip('"').strip("'") for t in re.split(r"[;\n\|]+", s) if t.strip()]
        if not tokens:
            tokens = [s]

        out = []
        seen = set()
        for t in tokens:
            p = str(_rt.Path(t))
            k = p.lower()
            if k in seen:
                continue
            seen.add(k)
            out.append(p)
        return out

    def read_required_dark_exposure(self, dark_path):
        """Read the dark exposure used for exposure-matched subtraction."""
        exp, _mon, _trans = self.parse_header(dark_path)
        try:
            value = float(exp)
        except (TypeError, ValueError) as exc:
            raise ValueError("dark exposure metadata is required for absolute reduction") from exc
        if not np.isfinite(value) or value <= 0:
            raise ValueError("dark exposure metadata must be finite and > 0")
        return value

    def build_integration_correction_kwargs(
        self,
        *,
        correct_solid_angle,
        error_model="none",
        mask=None,
        flat=None,
        polarization_factor=None,
    ):
        """Build the correction policy shared by K calibration and sample integration."""
        kwargs = {"correctSolidAngle": bool(correct_solid_angle)}
        error_name = str(error_model or "none").strip().lower()
        if error_name != "none":
            kwargs["error_model"] = error_name
        if mask is not None:
            kwargs["mask"] = mask
        if flat is not None:
            kwargs["flat"] = flat
        if polarization_factor is not None:
            factor = float(polarization_factor)
            if not np.isfinite(factor) or factor < -1.0 or factor > 1.0:
                raise ValueError("Polarization factor must be finite and in [-1, 1]")
            kwargs["polarization_factor"] = factor
        return kwargs

    def _optional_file_sha256(self, path):
        text = str(path or "").strip()
        if not text:
            return None
        if _rt.sha256_file is None:
            raise RuntimeError("CalibrationContext hashing support is unavailable")
        file_path = _rt.Path(text)
        if not file_path.is_file():
            raise FileNotFoundError(f"calibration context file not found: {file_path}")
        return _rt.sha256_file(file_path)

    def _current_mu_poni_snapshot(self):
        """Read the current PONI identity and photon energy for mu provenance."""

        snapshot = {
            "path": "",
            "sha256": None,
            "energy_kev": None,
            "error": None,
        }
        poni_var = getattr(self, "global_vars", {}).get("poni_path")
        path_text = str(
            poni_var.get() if poni_var is not None and hasattr(poni_var, "get") else ""
        ).strip()
        if not path_text:
            return snapshot
        path = _rt.Path(path_text).expanduser().resolve()
        snapshot["path"] = str(path)
        try:
            snapshot["sha256"] = self._optional_file_sha256(path)
            ai = _rt.pyFAI.load(path)
            wavelength_m = float(ai.wavelength)
            if not np.isfinite(wavelength_m) or wavelength_m <= 0:
                raise ValueError("PONI wavelength must be finite and > 0")
            snapshot["energy_kev"] = float(HC_KEV_A / (wavelength_m * 1e10))
        except Exception as exc:
            snapshot["error"] = f"{type(exc).__name__}: {exc}"
        return snapshot

    @staticmethod
    def _mu_payload_geometry_is_current(payload, snapshot):
        """Return True only when cached mu provenance still matches the PONI."""

        if not isinstance(payload, dict) or snapshot.get("error"):
            return False
        expected_path = str(payload.get("geometry_poni_path") or "")
        current_path = str(snapshot.get("path") or "")
        if expected_path != current_path:
            return False
        if payload.get("geometry_poni_sha256") != snapshot.get("sha256"):
            return False
        expected_energy = payload.get("geometry_energy_kev")
        current_energy = snapshot.get("energy_kev")
        if expected_energy is None or current_energy is None:
            return expected_energy is None and current_energy is None
        try:
            return bool(
                np.isclose(
                    float(expected_energy),
                    float(current_energy),
                    rtol=0.0,
                    atol=1.0e-12,
                )
            )
        except (TypeError, ValueError):
            return False

    def _refresh_and_verify_active_calibration_record(self, *, k_factor):
        """Re-read the active record and bind its K/context to the current cache."""
        if _rt._core_read_calibration_record is None:
            raise RuntimeError("calibration record support is unavailable")
        record_path = getattr(self, "calibration_record_path", None)
        if not str(record_path or "").strip():
            self.calibration_record_provenance_complete = False
            self.calibration_record_source_files_verified = False
            raise ValueError(
                "正式输出要求已加载的 CalibrationRecord；请在 Tab1 重新标定或加载完整记录。"
            )
        try:
            loaded = _rt._core_read_calibration_record(record_path)
        except Exception as exc:
            self.calibration_record_provenance_complete = False
            self.calibration_record_source_files_verified = False
            raise ValueError(
                f"正式输出前重新验证 CalibrationRecord 失败: {exc}"
            ) from exc

        cached_context = getattr(self, "calibration_context", None)
        if not isinstance(cached_context, _rt.CalibrationContext):
            self.calibration_record_provenance_complete = False
            self.calibration_record_source_files_verified = False
            raise ValueError("当前缓存缺少有效 CalibrationContext。")
        if not loaded.provenance_complete or loaded.provenance_missing:
            self.calibration_record_provenance_complete = False
            self.calibration_record_source_files_verified = False
            detail = ", ".join(loaded.provenance_missing) or "unknown provenance gap"
            raise ValueError("CalibrationRecord provenance 不完整: " + detail)
        if loaded.calibration_context.fingerprint() != cached_context.fingerprint():
            self.calibration_record_provenance_complete = False
            self.calibration_record_source_files_verified = False
            raise ValueError(
                "CalibrationRecord 的 CalibrationContext fingerprint 与当前缓存不一致；"
                "请重新加载记录。"
            )

        cached_k = getattr(self, "calibration_k_value", None)
        try:
            same_record_cache_k = np.isclose(
                float(loaded.k_factor), float(cached_k), rtol=1e-12, atol=0.0
            )
            same_record_requested_k = np.isclose(
                float(loaded.k_factor), float(k_factor), rtol=1e-12, atol=0.0
            )
        except (TypeError, ValueError):
            same_record_cache_k = False
            same_record_requested_k = False
        if not (same_record_cache_k and same_record_requested_k):
            self.calibration_record_provenance_complete = False
            self.calibration_record_source_files_verified = False
            raise ValueError(
                "CalibrationRecord K、当前缓存 K 与本次运行 K 不一致；请重新加载记录。"
            )

        self.calibration_record_provenance_complete = True
        self.calibration_record_source_files_verified = True
        return loaded

    def require_calibration_context_for_batch(
        self,
        *,
        k_factor,
        monitor_mode,
        poni_path,
        mask_path,
        flat_path,
        correct_solid_angle,
        polarization_factor,
    ):
        """Fail closed unless the active batch operator matches the calibrated K."""
        if _rt.CalibrationContext is None:
            raise RuntimeError("CalibrationContext support is unavailable")
        calibrated = getattr(self, "calibration_context", None)
        if not isinstance(calibrated, _rt.CalibrationContext):
            raise ValueError(
                "当前 K 没有 CalibrationContext；手工输入或旧版 K 禁止用于正式输出，请先在 Tab1 重新标定。"
            )
        provenance_missing = calibrated.provenance_missing_fields()
        if provenance_missing:
            raise ValueError(
                "Tab2 正式输出禁止使用来源不完整的 CalibrationContext；缺少: "
                + ", ".join(provenance_missing)
            )
        self._refresh_and_verify_active_calibration_record(k_factor=k_factor)
        calibrated_k = getattr(self, "calibration_k_value", None)
        try:
            same_k = np.isclose(float(k_factor), float(calibrated_k), rtol=1e-12, atol=0.0)
        except (TypeError, ValueError):
            same_k = False
        if not same_k:
            raise ValueError("当前 K 已在标定后被修改；请恢复标定 K 或重新运行 Tab1。")

        poni_text = str(poni_path or "").strip()
        if not poni_text:
            raise ValueError("PONI path is required for CalibrationContext validation")
        current = _rt.CalibrationContext(
            formula_version=WORKBENCH_FORMULA_VERSION,
            monitor_mode=str(monitor_mode).strip().lower(),
            poni_sha256=self._optional_file_sha256(poni_text),
            mask_sha256=self._optional_file_sha256(mask_path),
            flat_sha256=self._optional_file_sha256(flat_path),
            correct_solid_angle=bool(correct_solid_angle),
            polarization_factor=polarization_factor,
            standard_key=calibrated.standard_key,
            standard_thickness_cm=calibrated.standard_thickness_cm,
        )
        calibrated.assert_operator_compatible(current)
        return calibrated

    def require_trusted_k_for_external(
        self, k_factor, *, pipeline_mode=None, monitor_mode=None
    ):
        """Require Tab3 absolute scaling to use the active, provenance-backed K."""
        calibrated = getattr(self, "calibration_context", None)
        if _rt.CalibrationContext is None or not isinstance(calibrated, _rt.CalibrationContext):
            raise ValueError(
                "Tab3 正式绝对强度输出要求有效 CalibrationContext；"
                "默认、手工或旧版无来源 K 禁止使用，请先在 Tab1 标定或加载完整标定记录。"
            )
        provenance_missing = calibrated.provenance_missing_fields()
        if provenance_missing:
            raise ValueError(
                "Tab3 禁止使用来源不完整的 K；标定记录缺少: "
                + ", ".join(provenance_missing)
            )
        self._refresh_and_verify_active_calibration_record(k_factor=k_factor)
        calibrated_k = getattr(self, "calibration_k_value", None)
        try:
            trusted = (
                np.isfinite(float(k_factor))
                and np.isfinite(float(calibrated_k))
                and np.isclose(float(k_factor), float(calibrated_k), rtol=1e-12, atol=0.0)
            )
        except (TypeError, ValueError):
            trusted = False
        if not trusted:
            raise ValueError("Tab3 当前 K 与标定记录不匹配或已被修改；请恢复标定 K。")
        normalized_pipeline = str(pipeline_mode or "").strip().lower()
        if normalized_pipeline == "raw":
            raise ValueError(
                "Tab3 legacy raw 1D pipeline is disabled for formal absolute output: "
                "its dark-exposure and NIST blank normalization contract is not yet shared "
                "with the validated 2D workflow. Use relative input with explicit intensity "
                "state, or reintegrate the strict calibrated-2D package."
            )
        return calibrated

    def validate_standard_thickness_mm(self, standard_key, thickness_mm):
        """Enforce the certificate coupon thickness for NIST SRM 3600."""
        try:
            value = float(thickness_mm)
        except (TypeError, ValueError) as exc:
            raise ValueError("标准样厚度必须是有限数值。") from exc
        if not np.isfinite(value) or value <= 0:
            raise ValueError("标准样厚度必须 > 0 mm。")
        if _rt.normalize_standard_key is None:
            raise RuntimeError("calibration context support is unavailable")
        canonical_key = _rt.normalize_standard_key(standard_key)
        if canonical_key == "SRM3600" and not np.isclose(
            value, DEFAULT_STANDARD_THICKNESS_MM, rtol=0.0, atol=1e-12
        ):
            raise ValueError(
                f"NIST SRM 3600 必须使用证书厚度 {DEFAULT_STANDARD_THICKNESS_MM:.3f} mm，禁止覆盖。"
            )
        return value

    def build_calibration_uncertainty_payload(
        self,
        k_statistical_standard_uncertainty,
        k_standard_uncertainty,
        k_expanded_uncertainty,
        coverage_factor,
    ):
        """Delegate uncertainty normalization to the reusable scientific core."""
        if _rt._core_build_calibration_uncertainty_payload is None:
            raise RuntimeError("calibration record support is unavailable")
        return _rt._core_build_calibration_uncertainty_payload(
            k_statistical_standard_uncertainty,
            k_standard_uncertainty,
            k_expanded_uncertainty,
            coverage_factor,
        )

    def resolve_sample_thickness_config(self, *, mode, mu_value, fixed_thickness_mm):
        """Return the core thickness policy as a legacy mapping for GUI callers."""
        if _rt._core_resolve_sample_thickness_config is None:
            raise RuntimeError("calibration record support is unavailable")
        return _rt._core_resolve_sample_thickness_config(
            mode=mode,
            mu_value=mu_value,
            fixed_thickness_mm=fixed_thickness_mm,
        ).to_dict()

    def _norm_key(self, key):
        return str(key).strip().lower().replace("_", "").replace(" ", "")

    def _extract_float(self, value):
        if value is None:
            return None
        if isinstance(value, (int, float, np.number)):
            return float(value)

        s = str(value).strip()
        if not s:
            return None

        # 支持欧洲小数逗号，避免 "0,85" 无法解析
        if "," in s and "." not in s:
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")

        m = FLOAT_PATTERN.search(s)
        if not m:
            return None
        try:
            return float(m.group(0))
        except Exception:
            return None

    def _normalize_transmission(self, trans, raw=None, key=None):
        if trans is None:
            return None
        try:
            t = float(trans)
        except Exception:
            return None
        if not np.isfinite(t):
            return None
        raw_s = str(raw).strip().lower() if raw is not None else ""
        key_s = self._norm_key(key) if key is not None else ""

        # 透过率归一化策略：
        # 1) 明确百分号/percent/pct -> 按百分数处理
        # 2) Unhinted 1<T<2 is ambiguous and is rejected below.
        # 3) 2<=T<=100 is treated as a percent literal (e.g. 85 -> 0.85).
        has_pct_hint = (
            "%" in raw_s
            or "percent" in raw_s
            or "pct" in raw_s
            or "percent" in key_s
            or "pct" in key_s
        )
        if has_pct_hint:
            t /= 100.0
        elif 1.0 < t <= 2.0:
            # 移除激进截断，保留物理真实性
            pass
        elif 2.0 < t <= 100.0:
            t /= 100.0
        if not np.isfinite(t) or t <= 0:
            return None
        if t > 1.0:
            logger.warning(
                "Transmission T=%.4f > 1.0 (physically impossible); "
                "header value will be ignored.",
                t,
            )
            return None
        return t

    def _assert_same_shape(self, a, b, a_name, b_name):
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch: {a_name}{a.shape} vs {b_name}{b.shape}")

    def get_monitor_mode(self):
        mode = str(self.global_vars["monitor_mode"].get()).strip().lower()
        if mode not in MONITOR_NORM_MODES:
            raise ValueError(f"I0 归一化模式仅支持: {', '.join(MONITOR_NORM_MODES)}")
        return mode

    def monitor_norm_formula(self, mode):
        if mode == "rate":
            return "exp * I0 * T"
        if mode == "integrated":
            return "I0 * T"
        raise ValueError(f"未知 I0 归一化模式: {mode}")

    def compute_norm_factor(self, exp, mon, trans, mode):
        """Compute normalization factor via :func:`saxsabs.core.normalization.compute_norm_factor`."""
        val = _rt._core_compute_norm_factor(exp, mon, trans, mode)
        if not np.isfinite(val) and trans is not None:
            try:
                tv = float(trans)
                if tv > 1.0:
                    logger.warning(
                        "Transmission T=%.4f > 1.0 (physically impossible); "
                        "normalization factor set to NaN. Check header parsing.",
                        tv,
                    )
            except Exception:
                pass
        return val

    def parse_header(self, filepath, header_dict=None, *, return_timestamp=False):
        meta = {}

        def add_meta(k, v):
            if k is None or v is None:
                return
            nk = self._norm_key(k)
            if nk:
                meta[nk] = str(v).strip()

        exp_keys = ["exposuretime", "counttime", "acqtime", "exposure", "time"]
        mon_keys = ["monitor", "beammonitor", "ionchamber", "mon", "i0", "flux"]
        trans_keys = ["sampletransmission", "transmission", "trans", "abs"]
        exp_exact_only = {"time"}
        mon_exact_only = {"mon", "i0"}
        trans_exact_only = {"abs"}

        def get_val(keys, exact_only=None):
            exact_only = set(exact_only or [])
            # 1) exact
            for k in keys:
                if k in meta:
                    return meta[k], k

            # 2) prefix/suffix（避免通配 contains 误命中）
            for mk, mv in meta.items():
                for k in keys:
                    if k in exact_only:
                        continue
                    if mk.startswith(k) or mk.endswith(k):
                        return mv, mk

            # 3) contains 仅用于较长关键字
            for mk, mv in meta.items():
                for k in keys:
                    if k in exact_only or len(k) < 6:
                        continue
                    if k in mk:
                        return mv, mk
            return None, None

        def has_keys():
            exp_raw, _ = get_val(exp_keys, exact_only=exp_exact_only)
            mon_raw, _ = get_val(mon_keys, exact_only=mon_exact_only)
            trans_raw, _ = get_val(trans_keys, exact_only=trans_exact_only)
            return (exp_raw is not None) and (mon_raw is not None) and (trans_raw is not None)

        # 优先读取 FabIO header（对 tiff/edf 更稳健）
        need_text_fallback = True
        if header_dict is not None:
            for k, v in header_dict.items():
                add_meta(k, v)
            need_text_fallback = not has_keys()
        else:
            try:
                header = _rt._workbench_load_detector_header(filepath)
                for k, v in header.items():
                    add_meta(k, v)
                need_text_fallback = not has_keys()
            except Exception:
                need_text_fallback = True

        # 回退：从文件文本头提取
        if need_text_fallback:
            try:
                with open(filepath, "rb") as f:
                    head_bytes = f.read(65536)
                # 某些 TIFF 头字段由 NUL 分隔，先替换可降低键值粘连风险
                head_str = head_bytes.decode("utf-8", errors="ignore").replace("\x00", "\n")
                for line in head_str.splitlines():
                    line = line.strip().lstrip("#").strip()
                    if not line:
                        continue
                    parts = []
                    if "=" in line:
                        parts = line.split("=", 1)
                    elif ":" in line:
                        parts = line.split(":", 1)
                    else:
                        parts = line.split(None, 1)
                    if len(parts) == 2:
                        k = str(parts[0]).strip()
                        # 限制 key 形态，降低从二进制噪声中误解析的概率
                        if not re.match(r"^[A-Za-z_][A-Za-z0-9_\- ]{0,64}$", k):
                            continue
                        add_meta(k, parts[1])
            except Exception:
                pass

        # --- Prefer the core parser (deduplicates key-matching logic + better T handling) ---
        parsed_ts = None
        if return_timestamp:
            try:
                from saxsabs.io.parsers import extract_acquisition_timestamp as _ext_ts
                parsed_ts = _ext_ts(meta)
            except Exception:
                parsed_ts = None
        if _rt._core_parse_header_values is not None:
            try:
                c_exp, c_mon, c_trans = _rt._core_parse_header_values(meta)
                if return_timestamp:
                    return c_exp, c_mon, c_trans, parsed_ts
                return c_exp, c_mon, c_trans
            except Exception:
                pass

        exp_raw, exp_key = get_val(exp_keys, exact_only=exp_exact_only)
        mon_raw, _ = get_val(mon_keys, exact_only=mon_exact_only)
        trans_raw, trans_key = get_val(trans_keys, exact_only=trans_exact_only)

        exp = self._extract_float(exp_raw)
        mon = self._extract_float(mon_raw)
        trans = self._extract_float(trans_raw)

        # 时间单位兼容：ms/us 自动转为秒
        if exp is not None:
            exp_tag = f"{exp_key or ''} {exp_raw or ''}".lower()
            if "ms" in exp_tag:
                exp /= 1000.0
            elif "us" in exp_tag:
                exp /= 1_000_000.0

        trans = self._normalize_transmission(trans, raw=trans_raw, key=trans_key)
        if return_timestamp:
            return exp, mon, trans, parsed_ts
        return exp, mon, trans

    def normalize_header_dict(self, header_dict):
        meta = {}
        if not header_dict:
            return meta
        for k, v in header_dict.items():
            nk = self._norm_key(k)
            if nk:
                meta[nk] = str(v).strip()
        return meta

    def meta_get_raw(self, meta, keys):
        for k in keys:
            if k in meta:
                return meta[k], k
        for mk, mv in meta.items():
            for k in keys:
                if k in mk:
                    return mv, mk
        return None, None

    def value_with_unit_to_si(self, raw, target):
        val = self._extract_float(raw)
        if val is None:
            return None
        s = str(raw).lower() if raw is not None else ""

        if target == "distance_m":
            if "mm" in s:
                return val / 1000.0
            if "cm" in s:
                return val / 100.0
            if "um" in s or "micron" in s:
                return val / 1_000_000.0
            if "nm" in s:
                return val / 1_000_000_000.0
            if " m" in f" {s}" or s.endswith("m"):
                return val
            if val > 20:
                return val / 1000.0
            return val

        if target == "pixel_m":
            if "um" in s or "micron" in s:
                return val / 1_000_000.0
            if "mm" in s:
                return val / 1000.0
            if "nm" in s:
                return val / 1_000_000_000.0
            if " m" in f" {s}" or s.endswith("m"):
                return val
            if val > 10:
                return val / 1_000_000.0
            if val > 0.01:
                return val / 1000.0
            return val

        if target == "wavelength_a":
            if "nm" in s:
                return val * 10.0
            if "pm" in s:
                return val / 100.0
            if "m" in s and "mm" not in s and "um" not in s and "nm" not in s:
                return val * 1e10
            return val

        if target == "energy_kev":
            if "mev" in s:
                return val * 1000.0
            if "ev" in s and "kev" not in s:
                return val / 1000.0
            return val

        return val

    def extract_instrument_signature(self, filepath, header_dict=None, shape=None):
        meta = self.normalize_header_dict(header_dict)
        if not meta or shape is None:
            try:
                loaded = _rt._workbench_load_detector_image(filepath, dtype=None)
                if not meta:
                    meta = self.normalize_header_dict(loaded.header)
                if shape is None:
                    shape = tuple(loaded.data.shape)
            except Exception:
                pass

        wl_raw, _ = self.meta_get_raw(meta, ["wavelength", "lambda", "wave"])
        en_raw, _ = self.meta_get_raw(meta, ["energykev", "energy", "xrayenergy", "beamenergy"])
        dist_raw, _ = self.meta_get_raw(meta, ["detdistance", "distance", "sampledetdist", "camlength"])
        px1_raw, _ = self.meta_get_raw(meta, ["pixel1", "pixelsizey", "pixely", "ypixelsize"])
        px2_raw, _ = self.meta_get_raw(meta, ["pixel2", "pixelsizex", "pixelx", "xpixelsize"])
        det_raw, _ = self.meta_get_raw(meta, ["detector", "detectorname", "detector_model"])

        wl_a = self.value_with_unit_to_si(wl_raw, "wavelength_a")
        en_kev = self.value_with_unit_to_si(en_raw, "energy_kev")
        dist_m = self.value_with_unit_to_si(dist_raw, "distance_m")
        px1_m = self.value_with_unit_to_si(px1_raw, "pixel_m")
        px2_m = self.value_with_unit_to_si(px2_raw, "pixel_m")

        if wl_a is None and en_kev and en_kev > 0:
            wl_a = HC_KEV_A / en_kev
        if en_kev is None and wl_a and wl_a > 0:
            en_kev = HC_KEV_A / wl_a

        detector = None
        if det_raw is not None:
            detector_text = str(det_raw).strip()
            detector = detector_text or None
        image_shape = None
        if shape is not None:
            try:
                image_shape = tuple(int(value) for value in shape)
            except (TypeError, ValueError):
                image_shape = tuple(shape) if isinstance(shape, (tuple, list)) else None

        return {
            "distance_m": dist_m,
            "pixel1_m": px1_m,
            "pixel2_m": px2_m,
            "wavelength_a": wl_a,
            "energy_kev": en_kev,
            "detector": detector,
            "shape": image_shape,
            "path": str(filepath),
            "observed_fields": {
                "wavelength_a": wl_a is not None and np.isfinite(wl_a) and wl_raw is not None,
                "energy_kev": en_kev is not None and np.isfinite(en_kev) and en_raw is not None,
            },
        }

    def relative_diff(self, a, b):
        if a is None or b is None:
            return None
        if not (np.isfinite(a) and np.isfinite(b)):
            return None
        den = max(abs(a), 1e-12)
        return abs(a - b) / den

    def normalize_azimuth_deg(self, angle_deg):
        a = float(angle_deg)
        if not np.isfinite(a):
            raise ValueError(f"角度非法: {angle_deg}")
        return ((a + 180.0) % 360.0) - 180.0

    def resolve_sector_range(self, sec_min, sec_max):
        s1 = self.normalize_azimuth_deg(sec_min)
        s2 = self.normalize_azimuth_deg(sec_max)
        span = (s2 - s1 + 360.0) % 360.0
        if np.isclose(span, 0.0, atol=1e-9):
            raise ValueError("扇区角度范围无效：sec_min 与 sec_max 不能相同（模360）。")

        wrap = s1 > s2
        if wrap:
            segments = [(s1, 180.0), (-180.0, s2)]
        else:
            segments = [(s1, s2)]
        return s1, s2, wrap, segments

    def build_sector_mask(self, chi_deg, sec_min, sec_max):
        s1, s2, wrap, _ = self.resolve_sector_range(sec_min, sec_max)
        chi = np.asarray(chi_deg, dtype=np.float64)
        if wrap:
            mask = (chi >= s1) | (chi <= s2)
        else:
            mask = (chi >= s1) & (chi <= s2)
        return mask, s1, s2, wrap

    def _sector_value_token(self, value):
        s = f"{float(value):.3f}".rstrip("0").rstrip(".")
        if s in {"", "-0"}:
            s = "0"
        s = s.replace("-", "m").replace("+", "p").replace(".", "p")
        return s

    def sector_folder_name(self, idx, sec_min, sec_max):
        return f"sector_{int(idx):02d}_{self._sector_value_token(sec_min)}_to_{self._sector_value_token(sec_max)}"

    def parse_sector_specs(self, text, fallback_pair=None):
        raw = str(text).strip() if text is not None else ""
        pairs = []

        if raw:
            norm = (
                raw.replace("，", ",")
                .replace("；", ";")
                .replace("：", ":")
                .replace("～", "~")
                .replace("→", "->")
                .replace("至", "to")
            )
            pat = re.compile(
                r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(?:~|,|:|->|to)\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
                re.IGNORECASE,
            )
            for m in pat.finditer(norm):
                pairs.append((float(m.group(1)), float(m.group(2))))

            if not pairs:
                nums = [float(x) for x in FLOAT_PATTERN.findall(norm)]
                if len(nums) >= 2 and len(nums) % 2 == 0:
                    pairs = list(zip(nums[::2], nums[1::2], strict=True))

        if not pairs:
            if raw:
                raise ValueError(
                    "未解析到扇区范围。可用示例：-25~25;45~65 或 -25,25 45,65。"
                )
            if fallback_pair is not None:
                a, b = fallback_pair
                pairs = [(float(a), float(b))]
            else:
                raise ValueError("未提供扇区范围。")

        specs = []
        seen = set()
        for a, b in pairs:
            s1, s2, wrap, segments = self.resolve_sector_range(a, b)
            sig = (round(float(s1), 6), round(float(s2), 6))
            if sig in seen:
                continue
            seen.add(sig)
            idx = len(specs) + 1
            specs.append({
                "index": idx,
                "input_min": float(a),
                "input_max": float(b),
                "sec_min": float(s1),
                "sec_max": float(s2),
                "wrap": bool(wrap),
                "segments": list(segments),
                "label": f"[{s1:.2f},{s2:.2f}]",
                "key": self.sector_folder_name(idx, s1, s2),
            })

        if not specs:
            raise ValueError("扇区解析后为空，请检查输入。")
        return specs

    def get_t2_sector_specs(self):
        txt = self.t2_sector_ranges_text.get().strip() if hasattr(self, "t2_sector_ranges_text") else ""
        fallback = (float(self.t2_sec_min.get()), float(self.t2_sec_max.get()))
        return self.parse_sector_specs(txt, fallback_pair=fallback)

    def merge_integrate1d_results(self, results):
        if not results:
            raise ValueError("无可合并积分结果。")

        r0 = np.asarray(results[0].radial, dtype=np.float64)
        if r0.size < 2:
            raise ValueError("积分结果点数不足。")

        sum_w = np.zeros_like(r0, dtype=np.float64)
        sum_iw = np.zeros_like(r0, dtype=np.float64)
        sum_sw2 = np.zeros_like(r0, dtype=np.float64)
        sigma_unknown = np.zeros_like(r0, dtype=bool)

        for res in results:
            rr = np.asarray(res.radial, dtype=np.float64)
            if rr.shape != r0.shape or not np.allclose(rr, r0, rtol=1e-7, atol=1e-12, equal_nan=False):
                raise ValueError("分段扇区积分的 q 网格不一致，无法合并。")

            i = np.asarray(res.intensity, dtype=np.float64)
            if i.shape != r0.shape:
                raise ValueError("分段扇区积分的强度数组形状不一致，无法合并。")
            w = getattr(res, "count", None)
            if w is None:
                w = np.ones_like(i, dtype=np.float64)
            else:
                w = np.asarray(w, dtype=np.float64)
                if w.shape != r0.shape:
                    w = np.ones_like(i, dtype=np.float64)
            valid = np.isfinite(i) & np.isfinite(w) & (w > 0.0)
            w_eff = np.where(valid, w, 0.0)

            sum_iw += np.where(valid, i, 0.0) * w_eff
            sum_w += w_eff

            sigma = getattr(res, "sigma", None)
            if sigma is None:
                sigma_unknown |= valid
            else:
                s = np.asarray(sigma, dtype=np.float64)
                if s.shape != r0.shape:
                    sigma_unknown |= valid
                else:
                    sigma_valid = np.isfinite(s) & (s >= 0.0)
                    sigma_unknown |= valid & ~sigma_valid
                    term = np.where(valid & sigma_valid, s * w_eff, 0.0)
                    sum_sw2 += term * term

        i_merge = np.divide(sum_iw, sum_w, out=np.full_like(sum_iw, np.nan), where=sum_w > 0)
        sigma_merge = np.full_like(sum_w, np.nan)
        sigma_valid = (sum_w > 0) & ~sigma_unknown
        sigma_merge[sigma_valid] = np.sqrt(sum_sw2[sigma_valid]) / sum_w[sigma_valid]

        return SimpleNamespace(
            radial=r0,
            intensity=i_merge,
            sigma=sigma_merge,
            count=sum_w,
        )

    def integrate1d_sector(
        self,
        ai,
        img,
        npt,
        sec_min,
        sec_max,
        *,
        compute="auto",
        gpu_device=None,
        policy=None,
        return_resolution=False,
        **kwargs,
    ):
        s1, s2, wrap, segments = self.resolve_sector_range(sec_min, sec_max)
        requested_method = kwargs.pop("method", None)

        if len(segments) == 1:
            res, resolved = _rt.integrate1d_with_policy(
                ai,
                img,
                npt,
                requested_method=requested_method,
                compute=compute,
                gpu_device=gpu_device,
                policy=policy,
                unit="q_A^-1",
                azimuth_range=segments[0],
                **kwargs,
            )
            if return_resolution:
                return res, s1, s2, wrap, (resolved,)
            return res, s1, s2, wrap

        parts = []
        resolutions = []
        for seg in segments:
            part_res, part_resolved = _rt.integrate1d_with_policy(
                ai,
                img,
                npt,
                requested_method=requested_method,
                compute=compute,
                gpu_device=gpu_device,
                policy=policy,
                unit="q_A^-1",
                azimuth_range=seg,
                **kwargs,
            )
            parts.append(part_res)
            resolutions.append(part_resolved)
        res = self.merge_integrate1d_results(parts)
        if return_resolution:
            return res, s1, s2, wrap, tuple(resolutions)
        return res, s1, s2, wrap

    def check_instrument_consistency(self, file_paths, poni_path=None, tol_pct=0.5):
        try:
            tolerance_pct = float(tol_pct)
        except (TypeError, ValueError):
            return ["仪器一致性阈值必须是有限正数（单位：%）"]
        if not np.isfinite(tolerance_pct) or tolerance_pct <= 0:
            return ["仪器一致性阈值必须是有限正数（单位：%）"]
        if not file_paths:
            return []
        tol = max(tolerance_pct, 0.01) / 100.0
        sigs = []
        for fp in file_paths:
            try:
                loaded = _rt._workbench_load_detector_image(fp, dtype=None)
                d = loaded.data
                sig = self.extract_instrument_signature(
                    fp, header_dict=loaded.header, shape=d.shape
                )
                sigs.append(sig)
            except Exception as e:
                sigs.append({"path": str(fp), "shape": None, "error": str(e)})

        ref = sigs[0]
        fallback = self.session_geometry_fallback if isinstance(self.session_geometry_fallback, dict) else {}
        if fallback:
            for signature in sigs:
                for key in ("wavelength_a", "distance_m", "pixel1_m", "pixel2_m", "energy_kev"):
                    if signature.get(key) is None and fallback.get(key) is not None:
                        signature[key] = fallback.get(key)

        issues = []
        for signature in sigs:
            if "error" in signature:
                path_name = _rt.Path(signature.get("path", "")).name
                issues.append(
                    f"{path_name}: 无法读取文件头 ({signature['error']})"
                )
        if "error" in ref:
            return issues

        for signature in sigs:
            observed = signature.get("observed_fields", {})
            if not (
                observed.get("wavelength_a") and observed.get("energy_kev")
            ):
                continue
            wavelength_a = signature.get("wavelength_a")
            energy_kev = signature.get("energy_kev")
            if wavelength_a is None or energy_kev is None:
                continue
            product = float(wavelength_a) * float(energy_kev)
            relative_error = abs(product - HC_KEV_A) / HC_KEV_A
            if relative_error > tol:
                p = _rt.Path(signature.get("path", "")).name
                issues.append(
                    f"{p}: 波长与能量内部不一致，E·λ={product:.6g} keV·A "
                    f"(期望 {HC_KEV_A:.6g})"
                )

        for s in sigs[1:]:
            p = _rt.Path(s.get("path", "")).name
            if "error" in s:
                continue

            ref_shape = ref.get("shape")
            sample_shape = s.get("shape")
            if ref_shape != sample_shape and (ref_shape is not None or sample_shape is not None):
                issues.append(f"{p}: 图像尺寸不一致 {sample_shape} != {ref_shape}")

            ref_detector = ref.get("detector")
            sample_detector = s.get("detector")
            if ref_detector != sample_detector and (
                ref_detector is not None or sample_detector is not None
            ):
                issues.append(f"{p}: 探测器型号不一致 {sample_detector} != {ref_detector}")

            for key, label in [
                ("energy_kev", "能量(keV)"),
                ("wavelength_a", "波长(A)"),
                ("distance_m", "样探距(m)"),
                ("pixel1_m", "pixel1(m)"),
                ("pixel2_m", "pixel2(m)"),
            ]:
                sample_value = s.get(key)
                ref_value = ref.get(key)
                if sample_value is None or ref_value is None:
                    if sample_value != ref_value:
                        issues.append(f"{p}: {label} 信息缺失或不一致")
                    continue
                rd = self.relative_diff(sample_value, ref_value)
                if rd is not None and rd > tol:
                    issues.append(
                        f"{p}: {label} 偏差 {rd*100:.3f}% 超过阈值 {tol*100:.3f}%"
                    )

        if poni_path:
            try:
                ai = _rt.pyFAI.load(poni_path)
                def finite_positive(value):
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        return None
                    return number if np.isfinite(number) and number > 0 else None

                poni_values = {
                    "wavelength_a": (
                        finite_positive(getattr(ai, "wavelength", None)) * 1e10
                        if finite_positive(getattr(ai, "wavelength", None)) is not None
                        else None
                    ),
                    "distance_m": finite_positive(getattr(ai, "dist", None)),
                }
                detector = getattr(ai, "detector", None)
                poni_values["pixel1_m"] = finite_positive(
                    getattr(detector, "pixel1", None)
                )
                poni_values["pixel2_m"] = finite_positive(
                    getattr(detector, "pixel2", None)
                )
                for key, label, unit in (
                    ("wavelength_a", "波长", "A"),
                    ("distance_m", "样探距", "m"),
                    ("pixel1_m", "pixel1", "m"),
                    ("pixel2_m", "pixel2", "m"),
                ):
                    poni_value = poni_values[key]
                    header_value = ref.get(key)
                    rd = self.relative_diff(poni_value, header_value)
                    if rd is not None and rd > tol:
                        issues.append(
                            f"poni {label}与样品头信息不一致: "
                            f"{poni_value:.6g} {unit} vs {header_value:.6g} {unit}"
                        )
            except Exception as e:
                issues.append(f"无法读取 poni 做一致性检查: {e}")

        return issues

    def build_output_stem_map(self, files):
        name_count = {}
        for fp in files:
            stem = _rt.Path(fp).stem
            name_count[stem] = name_count.get(stem, 0) + 1

        def bounded_stem(candidate, source_path):
            if len(candidate) <= MAX_OUTPUT_STEM_LENGTH:
                return candidate
            try:
                source_key = str(_rt.Path(source_path).resolve())
            except OSError:
                source_key = str(source_path)
            digest = hashlib.sha256(
                source_key.casefold().encode("utf-8", errors="replace")
            ).hexdigest()[:12]
            suffix = f"_{digest}"
            prefix = candidate[: MAX_OUTPUT_STEM_LENGTH - len(suffix)].rstrip(
                " ._-"
            )
            return f"{prefix or 'sample'}{suffix}"

        used = set()
        out = {}
        for fp in files:
            p = _rt.Path(fp)
            stem = p.stem
            if name_count[stem] == 1:
                raw_candidate = stem
            else:
                raw_candidate = f"{p.parent.name}_{stem}"
            base = bounded_stem(raw_candidate, fp)
            candidate = base
            index = 2
            while candidate.casefold() in used:
                suffix = f"_{index}"
                candidate = f"{base[: MAX_OUTPUT_STEM_LENGTH - len(suffix)]}{suffix}"
                index += 1

            used.add(candidate.casefold())
            out[fp] = candidate
        return out

    def mode_output_path(self, save_dirs, mode, out_stem):
        ext = ".chi" if mode == "radial_chi" else ".dat"
        return save_dirs[mode] / f"{out_stem}{ext}"

    @staticmethod
    def validate_output_format_for_axis(output_format, x_label):
        """Fail early when a structured format cannot represent the profile axis."""
        fmt = str(output_format or "tsv").strip().lower()
        if fmt not in OUTPUT_FORMAT_TOKENS:
            raise ValueError(f"Unsupported output format: {output_format}")
        if fmt == "nxcansas_h5":
            if _rt.write_nxcansas_h5 is None:
                raise ValueError(
                    "NXcanSAS HDF5 output is unavailable; install it with: "
                    "pip install saxsabs[hdf5]"
                )
            try:
                import h5py  # noqa: F401
            except ImportError as exc:
                raise ValueError(
                    "NXcanSAS HDF5 output requires h5py; install it with: "
                    "pip install saxsabs[hdf5]"
                ) from exc
        if fmt in {"cansas_xml", "nxcansas_h5"} and str(x_label) != "Q_A^-1":
            raise ValueError(
                f"输出格式 {fmt} 要求 Q_A^-1 轴数据，当前为 {x_label}；"
                "请改用 TSV/CSV 或选择 Q 轴输入。"
            )
        return fmt

    def resolve_profile_output_path(self, out_path, output_format="tsv"):
        out_path = _rt.Path(out_path)
        fmt = str(output_format or "tsv").strip().lower()
        if fmt == "csv":
            return out_path.with_suffix(".csv")
        if fmt == "cansas_xml":
            return out_path.with_suffix(".xml")
        if fmt == "nxcansas_h5":
            return out_path.with_suffix(".h5")
        return out_path

    def build_sample_output_targets(self, context, out_stem):
        targets = []
        output_format = context.get("output_format", "tsv")
        for mode in context["selected_modes"]:
            if mode != "1d_sector":
                targets.append((
                    mode,
                    self.resolve_profile_output_path(
                        self.mode_output_path(context["save_dirs"], mode, out_stem),
                        output_format,
                    ),
                ))
                continue

            if context.get("sector_save_each", True):
                for spec in context.get("sector_specs", []):
                    d = context.get("sector_save_dirs", {}).get(spec["key"])
                    if d is None:
                        continue
                    targets.append((
                        f"1d_sector{spec['label']}",
                        self.resolve_profile_output_path(d / f"{out_stem}.dat", output_format),
                    ))

            if context.get("sector_save_combined", False):
                d = context.get("sector_combined_dir", None)
                if d is not None:
                    targets.append((
                        "1d_sector_sum",
                        self.resolve_profile_output_path(d / f"{out_stem}.dat", output_format),
                    ))
        return targets

    def profile_operator_metadata(
        self,
        calibration_context=None,
        *,
        corrections_applied=None,
        extra_corrections=None,
        k_factor=None,
        thickness_cm=None,
        thickness_source=None,
    ):
        """Return portable operator provenance for a project-owned 1-D export.

        ``corrections_applied`` is mandatory for paths such as Tab3 where the
        active K calibration context is not the same thing as the corrections
        performed on the imported profile.  Tab2 may omit it because its
        detector reduction is derived directly from the validated context.
        """
        active = (
            getattr(self, "calibration_context", None)
            if calibration_context is None
            else calibration_context
        )
        if active is None:
            return {}
        if _rt.CalibrationContext is None or not isinstance(active, _rt.CalibrationContext):
            raise ValueError("1-D export provenance requires a valid CalibrationContext")
        if _rt.serialize_correction_ledger is None:
            raise RuntimeError("intensity-state ledger support is unavailable")
        if corrections_applied is None:
            corrections = ["monitor", "transmission", "thickness", "k"]
            if active.dark_data_sha256:
                corrections.append("dark")
            if active.background_data_sha256:
                corrections.append("background")
            if active.correct_solid_angle:
                corrections.append("solid_angle")
            if active.polarization_factor is not None:
                corrections.append("polarization")
            if active.flat_sha256 is not None:
                corrections.append("flat_field")
        else:
            corrections = list(corrections_applied)
        if extra_corrections:
            corrections = list(corrections) + list(extra_corrections)
        serialized_corrections = _rt.serialize_correction_ledger(corrections)
        if k_factor is None:
            k_var = getattr(self, "global_vars", {}).get("k_factor")
            if k_var is not None and hasattr(k_var, "get"):
                k_factor = k_var.get()
        metadata = {
            "calibration_context_fingerprint": active.fingerprint(),
            "intensity_state": "absolute_cm^-1",
            "intensity_unit": "1/cm",
            "corrections_applied": serialized_corrections,
            "do_not_repeat": serialized_corrections,
        }
        if k_factor is not None and str(k_factor).strip():
            k_value = float(k_factor)
            if not np.isfinite(k_value) or k_value <= 0:
                raise ValueError("1-D export provenance requires finite positive K")
            metadata["k_factor"] = format(k_value, ".17g")
        if thickness_cm is not None:
            thickness_value = float(thickness_cm)
            if not np.isfinite(thickness_value) or thickness_value <= 0:
                raise ValueError("1-D export provenance requires finite positive thickness_cm")
            metadata["thickness_cm"] = format(thickness_value, ".17g")
            source = str(thickness_source or "").strip()
            if not source:
                raise ValueError("1-D export provenance requires thickness_source")
            metadata["thickness_source"] = source
        return metadata

    def save_profile_table(
        self,
        out_path,
        x,
        i_abs,
        i_err,
        x_label,
        output_format="tsv",
        run_policy=None,
        calibration_context=None,
        corrections_applied=None,
        extra_corrections=None,
        combined_uncertainty=None,
        uncertainty_metadata=None,
        thickness_cm=None,
        thickness_source=None,
        k_factor=None,
    ):
        # Origin-friendly text table: first row is column names, tab-separated.
        out_path = _rt.Path(out_path)
        output_format = self.validate_output_format_for_axis(output_format, x_label)
        base_path = self.resolve_profile_output_path(out_path, output_format)
        final_path = base_path
        overwrite_flag = (
            True
            if run_policy is None
            else bool(getattr(run_policy, "overwrite_existing", False))
        )
        always_run_mode = (
            run_policy is not None and getattr(run_policy, "mode", None) == "always-run"
        )
        if run_policy is not None:
            if _rt.resolve_output_path_for_write is not None:
                final_path = _rt.resolve_output_path_for_write(base_path, run_policy)
            elif base_path.exists() and not overwrite_flag:
                raise FileExistsError(f"existing output is not safe to overwrite: {base_path}")
        x_arr = np.asarray(x, dtype=np.float64)
        i_arr = np.asarray(i_abs, dtype=np.float64)
        e_arr = np.asarray(i_err, dtype=np.float64)
        combined_arr = (
            None
            if combined_uncertainty is None
            else np.asarray(combined_uncertainty, dtype=np.float64)
        )
        if combined_arr is not None and combined_arr.shape != e_arr.shape:
            raise ValueError("combined uncertainty must match statistical uncertainty shape")
        profile_metadata = self.profile_operator_metadata(
            calibration_context,
            corrections_applied=corrections_applied,
            extra_corrections=extra_corrections,
            k_factor=k_factor,
            thickness_cm=thickness_cm,
            thickness_source=thickness_source,
        )
        if uncertainty_metadata:
            profile_metadata.update(dict(uncertainty_metadata))
        compatibility_error = e_arr if combined_arr is None else combined_arr

        max_attempts = 128 if always_run_mode and _rt.resolve_output_path_for_write is not None else 1

        if output_format == "cansas_xml":
            if _rt.write_cansas1d_xml is None:
                raise RuntimeError("canSAS XML writer is unavailable.")
            for attempt in range(max_attempts):
                if attempt > 0:
                    final_path = _rt.resolve_output_path_for_write(base_path, run_policy)
                try:
                    _rt.write_cansas1d_xml(
                        final_path,
                        x_arr,
                        i_arr,
                        compatibility_error,
                        metadata=profile_metadata,
                        overwrite=overwrite_flag,
                    )
                    return final_path
                except FileExistsError:
                    if not always_run_mode or attempt + 1 >= max_attempts:
                        raise
            return final_path
        if output_format == "nxcansas_h5":
            if _rt.write_nxcansas_h5 is None:
                raise RuntimeError("NXcanSAS HDF5 writer is unavailable.")
            for attempt in range(max_attempts):
                if attempt > 0:
                    final_path = _rt.resolve_output_path_for_write(base_path, run_policy)
                try:
                    _rt.write_nxcansas_h5(
                        final_path,
                        x_arr,
                        i_arr,
                        compatibility_error,
                        metadata=profile_metadata,
                        overwrite=overwrite_flag,
                    )
                    return final_path
                except FileExistsError:
                    if not always_run_mode or attempt + 1 >= max_attempts:
                        raise
            return final_path

        # Keep statistical and combined-standard uncertainty distinct.  The
        # legacy Error column aliases the best available combined result.
        df = pd.DataFrame({
            x_label: x_arr,
            "I_abs_cm^-1": i_arr,
            "Error_cm^-1": compatibility_error,
            "Error_Statistical_cm^-1": e_arr,
            "Error_CombinedStandard_cm^-1": (
                np.full_like(e_arr, np.nan)
                if combined_arr is None
                else combined_arr
            ),
        })
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        sep = "," if output_format == "csv" else "\t"
        buf = io.StringIO(newline="")
        for key in (
            "calibration_context_fingerprint",
            "k_factor",
            "intensity_state",
            "intensity_unit",
            "corrections_applied",
            "do_not_repeat",
            "thickness_cm",
            "thickness_source",
            "buffer_source_name",
            "buffer_source_sha256",
            "buffer_alpha",
            "buffer_alpha_uncertainty",
            "fluorescence_method",
            "fluorescence_f0",
            "fluorescence_f0_uncertainty",
            "fluorescence_beta",
            "fluorescence_beta_uncertainty",
            "fluorescence_high_q_window",
            "fluorescence_source_name",
            "fluorescence_source_sha256",
            "uncertainty_model",
            "uncertainty_type",
        ):
            value = profile_metadata.get(key)
            if value is not None and str(value).strip():
                safe_value = sanitize_header_comment_text(value)
                buf.write(f"# {key}: {safe_value}\n")
        df.to_csv(
            buf,
            sep=sep,
            index=False,
            na_rep="NaN",
            float_format="%.10g",
            lineterminator="\n",
        )
        payload = buf.getvalue().encode("utf-8-sig")
        for attempt in range(max_attempts):
            if attempt > 0:
                final_path = _rt.resolve_output_path_for_write(base_path, run_policy)
            try:
                atomic_write_bytes(final_path, payload, overwrite=overwrite_flag)
                return final_path
            except FileExistsError:
                if not always_run_mode or attempt + 1 >= max_attempts:
                    raise
        return final_path

    def load_optional_array(self, path, name):
        if not path:
            return None
        p = _rt.Path(path)
        if p.suffix.lower() == ".npy":
            arr = np.load(path, allow_pickle=False)
        else:
            arr = _rt._workbench_load_detector_pixels(path, dtype=None)
        if arr is None:
            raise ValueError(f"{name} 文件无法读取: {path}")
        return np.asarray(arr)

    def profile_health_issue(self, i_abs):
        arr = np.asarray(i_abs, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size < 50:
            return None
        non_pos_frac = float(np.mean(arr <= 0))
        if non_pos_frac >= 0.98:
            return (
                f"积分结果异常：非正值比例 {non_pos_frac*100:.1f}% "
                "(疑似过扣背景或归一化设置错误)"
            )
        return None

    def build_reference_library(self, paths, *, return_rejections=False):
        return _rt._core_build_reference_library(
            paths,
            parse_header_fn=self.parse_header,
            return_rejections=return_rejections,
        )

    def reference_score(self, sample_meta, ref_meta, kind="bg"):
        return _rt._core_reference_score(sample_meta, ref_meta, kind=kind)

    def select_best_reference(self, sample_meta, refs, kind="bg", **kwargs):
        return _rt._core_select_best_reference(sample_meta, refs, kind=kind, **kwargs)

    def summarize_reference_rejections(self, rejected, limit=3):
        if not rejected:
            return ""
        parts = []
        for item in list(rejected)[:limit]:
            path = str(item.get("path", ""))
            name = _rt.Path(path).name if path else "<unknown>"
            reasons = item.get("reasons") or [item.get("reason", "rejected")]
            reason_text = ",".join(str(r) for r in reasons)
            score = item.get("score")
            score_text = ""
            try:
                if score is not None and np.isfinite(float(score)):
                    score_text = f" score={float(score):.3g}"
            except Exception:
                pass
            matched = item.get("matched_field_count")
            matched_text = f" matched={matched}" if matched is not None else ""
            parts.append(f"{name}: {reason_text}{score_text}{matched_text}")
        if len(rejected) > limit:
            parts.append(f"... {len(rejected) - limit} more")
        return " | ".join(parts)

    def resolve_t2_polarization(self):
        enabled_var = getattr(self, "t2_polarization_enabled", None)
        enabled = bool(enabled_var.get()) if enabled_var is not None else False
        if not enabled:
            return False, None

        try:
            pol = float(self.t2_polarization.get())
        except (_rt.tk.TclError, TypeError, ValueError) as exc:
            raise ValueError("Polarization factor must be in [-1, 1].") from exc
        if not np.isfinite(pol) or pol < -1.0 or pol > 1.0:
            raise ValueError("Polarization factor must be in [-1, 1].")
        return True, pol

    @staticmethod
    def _preflight_var_value(value, default=None):
        if value is None:
            return default
        try:
            value = value.get()
        except (AttributeError, _rt.tk.TclError, TypeError, ValueError):
            pass
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, _rt.Path):
            return str(value)
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    @staticmethod
    def _preflight_var_bool(value):
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    @staticmethod
    def _preflight_file_identity(path, *, active=True):
        text = str(path or "").strip()
        if not active:
            return {
                "path": "",
                "raw_path": text,
                "exists": False,
                "size": None,
                "mtime_ns": None,
                "sha256": None,
                "identity_active": False,
                "identity_valid": None,
                "identity_error": "input not enabled",
            }
        if not text:
            # An active input slot with no path is a missing identity.  Optional
            # slots call this helper with active=False when they are disabled.
            return {
                "path": "",
                "raw_path": "",
                "exists": False,
                "size": None,
                "mtime_ns": None,
                "sha256": None,
                "identity_active": True,
                "identity_valid": False,
                "identity_error": "path not supplied",
            }

        resolved = None

        def failed(*, exists, error, stat_result=None):
            return {
                "path": str(resolved) if resolved is not None else text,
                "raw_path": text,
                "exists": bool(exists),
                "size": int(stat_result.st_size) if stat_result is not None else None,
                "mtime_ns": int(stat_result.st_mtime_ns) if stat_result is not None else None,
                "sha256": None,
                "identity_active": True,
                "identity_valid": False,
                "identity_error": str(error),
            }

        try:
            resolved = _rt.Path(text).expanduser().resolve()
            before = resolved.stat()
            if not resolved.is_file():
                return failed(exists=True, error="path is not a regular file", stat_result=before)

            digest = hashlib.sha256()
            bytes_read = 0
            with resolved.open("rb") as stream:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    bytes_read += len(chunk)

            after = resolved.stat()
            if (
                bytes_read != int(before.st_size)
                or int(before.st_size) != int(after.st_size)
                or int(before.st_mtime_ns) != int(after.st_mtime_ns)
            ):
                return failed(
                    exists=True,
                    error="file changed while hashing",
                    stat_result=after,
                )
            return {
                "path": str(resolved),
                "raw_path": text,
                "exists": True,
                "size": int(after.st_size),
                "mtime_ns": int(after.st_mtime_ns),
                "sha256": digest.hexdigest(),
                "identity_active": True,
                "identity_valid": True,
                "identity_error": None,
            }
        except (OSError, RuntimeError) as exc:
            return failed(exists=False, error=f"file identity unavailable: {exc}")

    def _preflight_calibration_identity(self):
        context = getattr(self, "calibration_context", None)
        fingerprint = None
        if context is not None and hasattr(context, "fingerprint"):
            try:
                fingerprint = str(context.fingerprint())
            except (AttributeError, TypeError, ValueError):
                fingerprint = None
        record_path = str(getattr(self, "calibration_record_path", None) or "")
        return {
            "context_fingerprint": fingerprint,
            "record_path": record_path,
            "record_path_identity": self._preflight_file_identity(
                record_path,
                active=bool(record_path.strip()),
            ),
            "provenance_complete": self._preflight_var_value(
                getattr(self, "calibration_record_provenance_complete", None)
            ),
            "source_files_verified": self._preflight_var_value(
                getattr(self, "calibration_record_source_files_verified", None)
            ),
            "calibration_k": self._preflight_var_value(
                getattr(self, "calibration_k_value", None)
            ),
        }

    def _preflight_global_config(self, *, tab=None, reference_mode=None):
        global_vars = getattr(self, "global_vars", {}) or {}
        values = {
            key: self._preflight_var_value(value)
            for key, value in sorted(global_vars.items())
        }

        if reference_mode is None:
            reference_mode = self._preflight_var_value(
                getattr(self, "t2_ref_mode", None), default=""
            )
        reference_mode = str(reference_mode or "").strip().lower()
        for key in ("poni_path", "bg_path", "dark_path", "mask_path", "flat_path"):
            if key in values:
                raw_value = values[key]
                if key == "poni_path":
                    active = tab == "t2" and bool(str(raw_value or "").strip())
                elif key in {"bg_path", "dark_path"}:
                    active = tab == "t2" and reference_mode == "fixed"
                else:
                    active = tab == "t2" and bool(str(raw_value or "").strip())

                if key in {"bg_path", "dark_path"}:
                    paths = self.split_path_list(raw_value)
                    if not paths:
                        paths = [raw_value]
                else:
                    paths = [raw_value]
                values[f"{key}_identity"] = [
                    self._preflight_file_identity(path, active=active)
                    for path in paths
                ]
        return values

    def _t2_preflight_config(self):
        names = (
            "t2_mu", "t2_calc_mode", "t2_fixed_thk", "t2_ref_mode",
            "t2_error_model", "t2_apply_solid_angle", "t2_polarization_enabled",
            "t2_polarization", "t2_output_root", "t2_mask_path", "t2_flat_path",
            "t2_resume_enabled", "t2_overwrite", "t2_workers",
            "t2_strict_instrument", "t2_instr_tol_pct", "t2_alpha",
            "t2_alpha_enabled", "t2_fluo_enabled", "t2_fluo_method",
            "t2_fluo_f0", "t2_fluo_f0_uncertainty", "t2_fluo_beta",
            "t2_fluo_beta_uncertainty", "t2_fluo_qmin", "t2_fluo_qmax",
            "t2_fluo_path", "t2_output_format", "t2_export_cal2d",
            "t2_cal2d_dtype", "t2_cal2d_apply_flat", "t2_mode_full",
            "t2_mode_sector", "t2_mode_chi", "t2_sec_min", "t2_sec_max",
            "t2_sector_ranges_text", "t2_sector_save_each",
            "t2_sector_save_combined", "t2_rad_qmin", "t2_rad_qmax",
        )
        config = {
            name: self._preflight_var_value(getattr(self, name, None))
            for name in names
        }
        calc_mode = str(config.get("t2_calc_mode") or "fixed").strip().lower()
        reference_mode = str(config.get("t2_ref_mode") or "").strip().lower()
        if calc_mode != "auto":
            config["t2_mu"] = None
        for name in ("t2_mask_path", "t2_flat_path"):
            config[f"{name}_identity"] = self._preflight_file_identity(
                config[name], active=bool(str(config[name] or "").strip())
            )
        fluo_method = str(config.get("t2_fluo_method") or "").strip().lower()
        fluo_enabled = self._preflight_var_bool(config.get("t2_fluo_enabled"))
        config["t2_fluo_path_identity"] = self._preflight_file_identity(
            config["t2_fluo_path"],
            active=(
                fluo_enabled
                and fluo_method == "measured"
            ),
        )
        files = list(dict.fromkeys(str(item) for item in getattr(self, "t2_files", [])))
        bg_files = list(
            dict.fromkeys(str(item) for item in getattr(self, "t2_bg_candidates", []))
        )
        dark_files = list(
            dict.fromkeys(str(item) for item in getattr(self, "t2_dark_candidates", []))
        )
        config.update({
            "schema": "saxsabs-workbench-tab2-preflight-v1",
            "mu_provenance": (
                getattr(self, "t2_mu_provenance", None)
                if calc_mode == "auto"
                else None
            ),
            "files": [self._preflight_file_identity(path) for path in files],
            "bg_candidates": [
                self._preflight_file_identity(path, active=reference_mode == "auto")
                for path in bg_files
            ],
            "dark_candidates": [
                self._preflight_file_identity(path, active=reference_mode == "auto")
                for path in dark_files
            ],
            "global": self._preflight_global_config(
                tab="t2", reference_mode=config.get("t2_ref_mode")
            ),
            "calibration": self._preflight_calibration_identity(),
        })
        return config

    def _t3_preflight_config(self):
        names = (
            "t3_pipeline_mode", "t3_corr_mode", "t3_fixed_thk", "t3_x_mode",
            "t3_wavelength_a", "t3_meta_csv_path", "t3_bg1d_path",
            "t3_dark1d_path", "t3_output_root", "t3_use_meta_thk",
            "t3_sample_exp", "t3_sample_i0", "t3_sample_t", "t3_bg_exp",
            "t3_bg_i0", "t3_bg_t", "t3_sync_bg_from_global",
            "t3_resume_enabled", "t3_overwrite", "t3_buffer_enabled",
            "t3_buffer_path", "t3_alpha", "t3_alpha_uncertainty",
            "t3_fluo_enabled", "t3_fluo_method", "t3_fluo_f0",
            "t3_fluo_f0_uncertainty", "t3_fluo_beta", "t3_fluo_beta_uncertainty",
            "t3_fluo_qmin", "t3_fluo_qmax", "t3_fluo_path", "t3_output_format",
        )
        config = {
            name: self._preflight_var_value(getattr(self, name, None))
            for name in names
        }
        pipeline_mode = str(config.get("t3_pipeline_mode") or "").strip().lower()
        buffer_enabled = self._preflight_var_bool(config.get("t3_buffer_enabled"))
        fluo_method = str(config.get("t3_fluo_method") or "").strip().lower()
        fluo_enabled = self._preflight_var_bool(config.get("t3_fluo_enabled"))
        files = list(dict.fromkeys(str(item) for item in getattr(self, "t3_files", [])))
        active_paths = {
            "t3_meta_csv_path": pipeline_mode == "raw"
            and bool(str(config["t3_meta_csv_path"] or "").strip()),
            "t3_bg1d_path": pipeline_mode == "raw",
            "t3_dark1d_path": pipeline_mode == "raw"
            and bool(str(config["t3_dark1d_path"] or "").strip()),
            "t3_buffer_path": buffer_enabled,
            "t3_fluo_path": (
                fluo_enabled
                and fluo_method == "measured"
            ),
        }
        for name, active in active_paths.items():
            config[f"{name}_identity"] = self._preflight_file_identity(
                config[name], active=active
            )
        config.update({
            "schema": "saxsabs-workbench-tab3-preflight-v1",
            "files": [self._preflight_file_identity(path) for path in files],
            "global": self._preflight_global_config(tab="t3"),
            "calibration": self._preflight_calibration_identity(),
        })
        return config

    def _invalidate_workbench_preflight(self, tab):
        setattr(self, f"{tab}_preflight_approval", None)
        setattr(self, f"{tab}_preflight_fingerprint", None)
        setattr(self, f"{tab}_preflight_level", None)
        self._update_workflow_display(tab, "unchecked")
        button = getattr(self, f"{tab}_run_button", None)
        if button is not None:
            try:
                button.configure(state="disabled")
            except (AttributeError, _rt.tk.TclError):
                pass

    def _set_workbench_job_state(self, tab, state):
        """Record a small, testable lifecycle state for a Tab 2/3 job."""
        normalized_state = str(state)
        setattr(self, f"{tab}_job_status", normalized_state)
        if normalized_state in {"running", "completed", "failed"}:
            self._update_workflow_display(tab, normalized_state)
        if normalized_state in {"running", "completed", "failed"}:
            self._workbench_last_job_tab = tab
        status_keys = {
            "running": "status_batch_running",
            "completed": "status_batch_completed",
            "failed": "status_batch_failed",
        }
        key = status_keys.get(normalized_state)
        if key is None or not hasattr(self, "_status_var"):
            return
        try:
            self._status_var.set(self.tr(key))
        except (AttributeError, _rt.tk.TclError, TypeError, ValueError):
            pass

    def _refresh_workbench_job_status_text(self):
        """Re-localize the visible status bar without changing job state."""
        if not hasattr(self, "_status_var"):
            return
        status_keys = {
            "running": "status_batch_running",
            "completed": "status_batch_completed",
            "failed": "status_batch_failed",
        }
        preferred = getattr(self, "_workbench_last_job_tab", None)
        tabs = [preferred] if preferred in {"t2", "t3"} else []
        tabs.extend(tab for tab in ("t2", "t3") if tab not in tabs)
        for tab in tabs:
            state = getattr(self, f"{tab}_job_status", None)
            key = status_keys.get(str(state))
            if key is None:
                continue
            try:
                self._status_var.set(self.tr(key))
            except (AttributeError, _rt.tk.TclError, TypeError, ValueError):
                pass
            return

    def _reset_workbench_job_state(self, tab):
        """Clear stale progress before any new preflight or execution work."""
        bar = getattr(self, "prog_bar" if tab == "t2" else "t3_prog_bar", None)
        if bar is not None:
            try:
                bar["value"] = 0
            except (AttributeError, KeyError, _rt.tk.TclError, TypeError, ValueError):
                pass
        self._set_workbench_job_state(tab, "idle")

    def _mark_workbench_job_failed(self, tab):
        """Never leave a failed job displaying the previous run's 100 percent."""
        bar = getattr(self, "prog_bar" if tab == "t2" else "t3_prog_bar", None)
        if bar is not None:
            try:
                bar["value"] = 0
            except (AttributeError, KeyError, _rt.tk.TclError, TypeError, ValueError):
                pass
        self._set_workbench_job_state(tab, "failed")

    def _bind_preflight_invalidation(self, tab, variables):
        for variable in variables:
            if variable is None or not hasattr(variable, "trace_add"):
                continue
            variable.trace_add(
                "write", lambda *_args, target=tab: self._invalidate_workbench_preflight(target)
            )

    def _record_workbench_preflight(self, tab, gate):
        if _rt.approve_preflight is None:
            raise RuntimeError("Workbench preflight safety helper is unavailable.")
        config = self._t2_preflight_config() if tab == "t2" else self._t3_preflight_config()
        approval = _rt.approve_preflight(config, gate.level)
        setattr(self, f"{tab}_preflight_approval", approval)
        setattr(self, f"{tab}_preflight_fingerprint", approval.fingerprint)
        setattr(self, f"{tab}_preflight_level", approval.level)
        self._update_workflow_display(tab, str(approval.level))
        button = getattr(self, f"{tab}_run_button", None)
        if button is not None:
            try:
                button.configure(state="normal" if approval.allows_run else "disabled")
            except (AttributeError, _rt.tk.TclError):
                pass
        return approval

    def _require_current_workbench_preflight(self, tab):
        if _rt.require_current_preflight is None:
            raise RuntimeError("Run blocked: workbench preflight safety helper is unavailable.")
        config = self._t2_preflight_config() if tab == "t2" else self._t3_preflight_config()
        invalid_paths = []

        def collect(value):
            if isinstance(value, dict):
                if "identity_valid" in value and "path" in value:
                    if value.get("identity_valid") is False:
                        invalid_paths.append(
                            str(value.get("path") or "<unspecified>")
                        )
                for nested in value.values():
                    collect(nested)
            elif isinstance(value, (list, tuple)):
                for nested in value:
                    collect(nested)

        collect(config)
        if invalid_paths:
            preview = ", ".join(dict.fromkeys(invalid_paths))
            raise RuntimeError(
                "Run blocked: input file identity is missing, unreadable, or changed "
                f"({preview}); run Dry Check again."
            )
        approval = getattr(self, f"{tab}_preflight_approval", None)
        return _rt.require_current_preflight(approval, config)

    def _evaluate_preflight_gate(self, total_files, failed_files, warnings_count, risky_files=0):
        return _rt.evaluate_preflight_gate(
            total_files=total_files,
            failed_files=failed_files,
            warning_count=warnings_count,
            risky_files=risky_files,
        )

    def _preflight_label_text(self, gate):
        if self.language == "en":
            return (
                f"Preflight Gate: {gate.level} | score={gate.score} | "
                f"files={gate.total_files}, failed={gate.failed_files}, "
                f"warnings={gate.warning_count}, risky={gate.risky_files}"
            )
        return (
            f"预检关卡: {gate.level} | score={gate.score} | "
            f"文件={gate.total_files}, 失败={gate.failed_files}, "
            f"警告={gate.warning_count}, 风险={gate.risky_files}"
        )

    @staticmethod
    def _discover_calibration_folder_fallback(folder):
        """Deterministic fallback discovery for calibration assets when core.discovery is unavailable."""
        root = _rt.Path(folder).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Directory does not exist: {root}")
        image_exts = {".tif", ".tiff", ".edf", ".cbf"}
        mask_exts = {".tif", ".tiff", ".edf", ".npy"}
        found = {
            "poni": None,
            "std": None,
            "bg": None,
            "dark": None,
            "mask": None,
            "flat": None,
            "samples": [],
            "warnings": [],
            "source": "workbench_fallback",
        }
        all_files = sorted(
            (p for p in root.rglob("*") if p.is_file()),
            key=lambda p: (len(p.parts), p.name.casefold()),
        )
        for path in all_files:
            suffix = path.suffix.lower()
            stem = path.stem.casefold()
            if suffix == ".poni" and found["poni"] is None:
                found["poni"] = str(path)
                continue
            if suffix in mask_exts and any(tok in stem for tok in ("mask", "badpixel")):
                if found["mask"] is None:
                    found["mask"] = str(path)
                continue
            if suffix in mask_exts and any(tok in stem for tok in ("flat", "flatfield")):
                if found["flat"] is None:
                    found["flat"] = str(path)
                continue
            if suffix not in image_exts:
                continue
            if any(tok in stem for tok in ("dark", "drk")):
                if found["dark"] is None:
                    found["dark"] = str(path)
            elif any(tok in stem for tok in ("blank", "empty", "bkg", "background", "_bg", "bg_", "air")):
                if found["bg"] is None:
                    found["bg"] = str(path)
            elif any(tok in stem for tok in ("srm3600", "srm_3600", "3600", "glassy", "gc", "std", "standard", "lupolen", "water")):
                if found["std"] is None:
                    found["std"] = str(path)
            else:
                found["samples"].append(str(path))
        return found

    def discover_calibration_folder(self, folder):
        """Discover calibration assets using saxsabs.core.discovery when installed, else fallback."""
        root = _rt.Path(folder).expanduser().resolve()
        if _rt._core_discover_dataset is not None:
            try:
                summary = _rt._core_discover_dataset(root, recursive=True, read_headers=True)

                def _asset_path(asset):
                    if asset is None:
                        return None
                    return str(getattr(asset, "path", asset))

                return {
                    "poni": _asset_path(getattr(summary, "recommended_geometry", None)),
                    "std": _asset_path(getattr(summary, "recommended_standard", None)),
                    "bg": _asset_path(getattr(summary, "recommended_background", None)),
                    "dark": _asset_path(getattr(summary, "recommended_dark", None)),
                    "mask": _asset_path(getattr(summary, "recommended_mask", None)),
                    "flat": _asset_path(getattr(summary, "recommended_flat", None)),
                    "samples": [
                        _asset_path(item)
                        for item in (getattr(summary, "samples", ()) or ())
                        if _asset_path(item)
                    ],
                    "warnings": list(getattr(summary, "warnings", ()) or ()),
                    "source": "saxsabs.core.discovery",
                }
            except Exception as exc:
                logger.warning("Core discovery fallback triggered: %s", exc)
        return self._discover_calibration_folder_fallback(root)

    def autofill_calibration_folder(self, folder=None, *, overwrite_existing=False):
        """Scan a folder and populate empty calibration fields with explicit report logging."""
        if folder is None:
            folder = _rt.filedialog.askdirectory(
                parent=self.root, title=self.tr("t1_autofill_title")
            )
            if not folder:
                return {}
        try:
            discovered = self.discover_calibration_folder(folder)
        except Exception as exc:
            self.show_error("t1_autofill_title", str(exc))
            return {}

        slot_map = (
            ("std", self.t1_files.get("std") if hasattr(self, "t1_files") else None, self.on_load_std_t1, "Standard"),
            ("bg", self.global_vars.get("bg_path"), self.on_load_bg_t1, "Background"),
            ("dark", self.global_vars.get("dark_path"), None, "Dark"),
            ("poni", self.global_vars.get("poni_path"), None, "PONI"),
            ("mask", self.global_vars.get("mask_path"), None, "Mask"),
            ("flat", self.global_vars.get("flat_path"), None, "Flat"),
        )
        applied = {}
        for key, variable, callback, label in slot_map:
            candidate = discovered.get(key)
            if not candidate or variable is None:
                continue
            current = str(variable.get() or "").strip()
            if current and not overwrite_existing:
                continue
            variable.set(candidate)
            applied[key] = candidate
            if callback is not None:
                try:
                    callback(candidate)
                except Exception as exc:
                    self.report(f"[WARNING] Header read failed for {label} ({_rt.Path(candidate).name}): {exc}")

        if applied:
            summary_items = ", ".join(f"{k}={_rt.Path(v).name}" for k, v in applied.items())
            self.report(
                f"[Auto-detect | {discovered.get('source', 'fallback')}] Populated: {summary_items}"
            )
        else:
            self.report(
                f"[Auto-detect] No empty calibration slots filled from: {folder}"
            )
        for warning in discovered.get("warnings", ()):
            self.report(f"[WARNING] Discovery: {warning}")
        if hasattr(self, "_refresh_step_indicators"):
            self._refresh_step_indicators()
        return applied

    def build_workbench_profile_payload(self, *, name="Workbench Profile", description=""):
        """Build a reusable profile payload compatible with saxsabs.calibration_profile.v1."""
        std_key = (
            str(self.t1_std_type.get() or "SRM3600")
            if hasattr(self, "t1_std_type")
            else "SRM3600"
        )
        std_thk_cm = (DEFAULT_STANDARD_THICKNESS_MM / 10.0) if std_key == "SRM3600" else None
        if std_key != "SRM3600" and hasattr(self, "t1_params") and "std_thk" in self.t1_params:
            try:
                thk_mm = float(self.t1_params["std_thk"].get())
                if math.isfinite(thk_mm) and thk_mm > 0:
                    std_thk_cm = thk_mm / 10.0
            except Exception:
                pass
        water_temp = None
        if std_key == "Water_20C" and hasattr(self, "t1_water_temp"):
            try:
                temp_val = float(self.t1_water_temp.get())
                if math.isfinite(temp_val):
                    water_temp = temp_val
            except Exception:
                water_temp = None
        pol_enabled = bool(self.global_vars["polarization_enabled"].get())
        pol_factor = None
        if pol_enabled:
            try:
                pol_factor = float(self.global_vars["polarization_factor"].get())
            except (_rt.tk.TclError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Polarization factor must be finite and in [-1, 1] when enabled."
                ) from exc
            if not math.isfinite(pol_factor) or not (-1.0 <= pol_factor <= 1.0):
                raise ValueError(
                    "Polarization factor must be finite and in [-1, 1] when enabled."
                )

        ui_prefs = {
            "t2_mode_full": bool(self.t2_mode_full.get()) if hasattr(self, "t2_mode_full") else True,
            "t2_mode_sector": bool(self.t2_mode_sector.get()) if hasattr(self, "t2_mode_sector") else False,
            "t2_mode_chi": bool(self.t2_mode_chi.get()) if hasattr(self, "t2_mode_chi") else False,
            "t2_sec_min": float(self.t2_sec_min.get()) if hasattr(self, "t2_sec_min") else -20.0,
            "t2_sec_max": float(self.t2_sec_max.get()) if hasattr(self, "t2_sec_max") else 20.0,
            "t2_sector_ranges_text": str(self.t2_sector_ranges_text.get()) if hasattr(self, "t2_sector_ranges_text") else "",
            "t2_sector_save_each": bool(self.t2_sector_save_each.get()) if hasattr(self, "t2_sector_save_each") else True,
            "t2_sector_save_combined": bool(self.t2_sector_save_combined.get()) if hasattr(self, "t2_sector_save_combined") else False,
            "t2_rad_qmin": float(self.t2_rad_qmin.get()) if hasattr(self, "t2_rad_qmin") else 0.5,
            "t2_rad_qmax": float(self.t2_rad_qmax.get()) if hasattr(self, "t2_rad_qmax") else 2.5,
            "t2_error_model": str(self.t2_error_model.get()) if hasattr(self, "t2_error_model") else "azimuthal",
            "t2_output_format": str(self.t2_output_format.get()) if hasattr(self, "t2_output_format") else "tsv",
            "t2_export_cal2d": bool(self.t2_export_cal2d.get()) if hasattr(self, "t2_export_cal2d") else False,
            "t2_cal2d_dtype": str(self.t2_cal2d_dtype.get()) if hasattr(self, "t2_cal2d_dtype") else "float32",
            "t2_cal2d_apply_flat": bool(self.t2_cal2d_apply_flat.get()) if hasattr(self, "t2_cal2d_apply_flat") else True,
            "t2_ref_mode": str(self.t2_ref_mode.get()) if hasattr(self, "t2_ref_mode") else "fixed",
            "t2_strict_instrument": bool(self.t2_strict_instrument.get()) if hasattr(self, "t2_strict_instrument") else True,
            "t3_corr_mode": str(self.t3_corr_mode.get()) if hasattr(self, "t3_corr_mode") else "k_over_d",
            "t3_x_mode": str(self.t3_x_mode.get()) if hasattr(self, "t3_x_mode") else "auto",
            "t3_output_format": str(self.t3_output_format.get()) if hasattr(self, "t3_output_format") else "tsv",
            "calibration_record_path": (
                str(self.calibration_record_path) if self.calibration_record_path else None
            ),
        }

        def _nonempty(val):
            text = str(val or "").strip()
            return text or None

        paths_obj = {
            "poni": _nonempty(self.global_vars["poni_path"].get()),
            "mask": _nonempty(self.global_vars["mask_path"].get()),
            "flat": _nonempty(self.global_vars["flat_path"].get()),
            "standard": _nonempty(
                self.t1_files["std"].get() if hasattr(self, "t1_files") else ""
            ),
            "background": _nonempty(self.global_vars["bg_path"].get()),
            "dark": _nonempty(self.global_vars["dark_path"].get()),
        }

        return {
            "schema": _rt._CORE_CALIBRATION_PROFILE_SCHEMA,
            "name": str(name or "Workbench Profile").strip() or "Workbench Profile",
            "description": str(description or "").strip(),
            "standard_key": std_key,
            "standard_thickness_cm": std_thk_cm,
            "water_temperature_C": water_temp,
            "monitor_mode": str(self.global_vars["monitor_mode"].get() or "rate"),
            "formula_version": WORKBENCH_FORMULA_VERSION,
            "correct_solid_angle": bool(self.global_vars["apply_solid_angle"].get()),
            "polarization_factor": pol_factor,
            "thickness_mode": "fixed",
            "paths": paths_obj,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "metadata": {"workbench_ui": ui_prefs},
        }

    def save_workbench_profile(self, path, *, name="Workbench Profile", description=""):
        """Persist a reusable calibration/workflow profile using core API when available."""
        target = _rt.Path(path).expanduser().resolve()
        payload = self.build_workbench_profile_payload(name=name, description=description)
        paths_obj = payload.get("paths") or {}
        if _rt._CoreCalibrationProfile is not None:
            profile = _rt._CoreCalibrationProfile(
                name=payload["name"],
                description=payload["description"],
                standard_key=payload["standard_key"],
                standard_thickness_cm=payload["standard_thickness_cm"],
                water_temperature_C=payload["water_temperature_C"],
                monitor_mode=payload["monitor_mode"],
                formula_version=payload["formula_version"],
                correct_solid_angle=payload["correct_solid_angle"],
                polarization_factor=payload["polarization_factor"],
                thickness_mode=payload["thickness_mode"],
                poni_path=paths_obj.get("poni"),
                mask_path=paths_obj.get("mask"),
                flat_path=paths_obj.get("flat"),
                standard_path=paths_obj.get("standard"),
                background_path=paths_obj.get("background"),
                dark_path=paths_obj.get("dark"),
                calibration_context=self.calibration_context,
                metadata=payload["metadata"],
            )
            profile.save(target, overwrite=True)
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return target

    def load_workbench_profile(self, path):
        """Load a reusable profile JSON safely without bypassing calibration record verification."""
        profile_file = _rt.Path(path).expanduser().resolve()
        if not profile_file.is_file():
            raise FileNotFoundError(f"Profile file not found: {profile_file}")

        raw_payload = json.loads(profile_file.read_text(encoding="utf-8"))
        if not isinstance(raw_payload, dict):
            raise ValueError("Profile payload must be a JSON object")

        raw_schema = raw_payload.get("schema")
        core_schemas = {_rt._CORE_CALIBRATION_PROFILE_SCHEMA, "saxsabs.calibration_profile.v1"}
        legacy_schemas = {
            "saxsabs.workbench.profile.v1",
            "saxsabs.session.v1",
            "saxsabs.workbench.session.v1",
        }
        if raw_schema is not None and str(raw_schema) not in (core_schemas | legacy_schemas):
            raise ValueError(f"Unsupported profile schema: {raw_schema!r}")

        loaded_profile = None
        if _rt._CoreCalibrationProfile is not None and str(raw_schema) in core_schemas:
            # Never swallow integrity/tamper/validation failures for calibration_profile.v1.
            loaded_profile = _rt._CoreCalibrationProfile.load(profile_file, verify_files=False)
            payload = loaded_profile.to_dict()
        else:
            payload = raw_payload

        if not isinstance(payload, dict):
            raise ValueError("Profile payload must be a JSON object")

        # Apply non-measured calibration settings cleanly
        monitor_mode = str(payload.get("monitor_mode") or "").strip().lower()
        if monitor_mode in MONITOR_NORM_MODES:
            self.global_vars["monitor_mode"].set(monitor_mode)
        if "correct_solid_angle" in payload and payload["correct_solid_angle"] is not None:
            self.global_vars["apply_solid_angle"].set(bool(payload["correct_solid_angle"]))
        pol = payload.get("polarization_factor")
        if pol is not None:
            pol_val = float(pol)
            if not math.isfinite(pol_val) or not (-1.0 <= pol_val <= 1.0):
                raise ValueError("Profile polarization_factor must be finite and in [-1, 1]")
            self.global_vars["polarization_enabled"].set(True)
            self.global_vars["polarization_factor"].set(pol_val)
        elif "polarization_factor" in payload:
            self.global_vars["polarization_enabled"].set(False)
            self.global_vars["polarization_factor"].set(0.0)

        std_key = str(payload.get("standard_key") or "").strip()
        if std_key and hasattr(self, "t1_std_combo") and hasattr(self, "_t1_std_option_map"):
            label = next(
                (opt for opt, key in self._t1_std_option_map.items() if key == std_key),
                None,
            )
            if label is not None:
                self.t1_std_combo.set(label)
                self._on_std_type_changed()
        if (
            std_key != "SRM3600"
            and payload.get("standard_thickness_cm") is not None
            and hasattr(self, "t1_params")
            and "std_thk" in self.t1_params
        ):
            thk_cm_val = float(payload["standard_thickness_cm"])
            if math.isfinite(thk_cm_val) and thk_cm_val > 0:
                self.t1_params["std_thk"].set(thk_cm_val * 10.0)
        if payload.get("water_temperature_C") is not None and hasattr(self, "t1_water_temp"):
            temp_val = float(payload["water_temperature_C"])
            if math.isfinite(temp_val):
                self.t1_water_temp.set(temp_val)

        nested_paths = payload.get("paths") if isinstance(payload.get("paths"), dict) else {}

        def _extract_profile_path(short_key, flat_key):
            if loaded_profile is not None:
                direct = getattr(loaded_profile, flat_key, None)
                if direct:
                    return direct
            nested_val = nested_paths.get(short_key)
            if nested_val:
                return nested_val
            return payload.get(flat_key)

        profile_dir = profile_file.parent
        for short_key, flat_key, var_key in (
            ("poni", "poni_path", "poni_path"),
            ("mask", "mask_path", "mask_path"),
            ("flat", "flat_path", "flat_path"),
            ("background", "background_path", "bg_path"),
            ("dark", "dark_path", "dark_path"),
        ):
            raw = _extract_profile_path(short_key, flat_key)
            if not raw:
                continue
            if var_key == "bg_path" and ";" in str(raw):
                parts = [p.strip() for p in str(raw).split(";") if p.strip()]
                resolved_parts = [self._resolve_session_path(profile_dir, p) for p in parts]
                if resolved_parts and all(_rt.Path(p).is_file() for p in resolved_parts):
                    self.global_vars[var_key].set(";".join(resolved_parts))
                continue
            resolved = self._resolve_session_path(profile_dir, raw)
            if _rt.Path(resolved).is_file():
                self.global_vars[var_key].set(resolved)
        std_raw = _extract_profile_path("standard", "standard_path")
        if std_raw and hasattr(self, "t1_files"):
            resolved_std = self._resolve_session_path(profile_dir, std_raw)
            if _rt.Path(resolved_std).is_file():
                self.t1_files["std"].set(resolved_std)

        # Apply optional UI preferences (never fabricating measured thickness/T/I0/K)
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
        ui_prefs = metadata.get("workbench_ui") if isinstance(metadata.get("workbench_ui"), dict) else {}
        bool_attrs = (
            "t2_mode_full",
            "t2_mode_sector",
            "t2_mode_chi",
            "t2_sector_save_each",
            "t2_sector_save_combined",
            "t2_export_cal2d",
            "t2_cal2d_apply_flat",
            "t2_strict_instrument",
        )
        for attr in bool_attrs:
            if attr in ui_prefs and hasattr(self, attr):
                getattr(self, attr).set(bool(ui_prefs[attr]))
        float_attrs = ("t2_sec_min", "t2_sec_max", "t2_rad_qmin", "t2_rad_qmax")
        for attr in float_attrs:
            if attr in ui_prefs and hasattr(self, attr):
                val = float(ui_prefs[attr])
                if math.isfinite(val):
                    getattr(self, attr).set(val)
        str_choices = {
            "t2_error_model": {"azimuthal", "poisson", "none"},
            "t2_output_format": set(OUTPUT_FORMAT_TOKENS),
            "t2_cal2d_dtype": {"float32", "float64"},
            "t2_ref_mode": {"fixed", "auto"},
            "t3_corr_mode": {"k_over_d", "k_only"},
            "t3_x_mode": {"auto", "q_A^-1", "two_theta_deg", "chi_deg"},
            "t3_output_format": set(OUTPUT_FORMAT_TOKENS),
        }
        for attr, allowed in str_choices.items():
            if attr in ui_prefs and hasattr(self, attr) and str(ui_prefs[attr]) in allowed:
                getattr(self, attr).set(str(ui_prefs[attr]))
        if "t2_sector_ranges_text" in ui_prefs and hasattr(self, "t2_sector_ranges_text"):
            self.t2_sector_ranges_text.set(str(ui_prefs["t2_sector_ranges_text"] or ""))

        # Load linked calibration record ONLY through the verified loader
        record_raw = ui_prefs.get("calibration_record_path") or payload.get("calibration_record_path")
        if record_raw:
            record_resolved = _rt.Path(self._resolve_session_path(profile_dir, record_raw))
            if record_resolved.is_file():
                try:
                    self.load_calibration_record(record_resolved)
                except Exception as exc:
                    self._clear_calibration_state()
                    self.report(f"[WARNING] Linked calibration record rejected: {exc}")

        if hasattr(self, "_refresh_output_format_combos"):
            self._refresh_output_format_combos()
        if hasattr(self, "_refresh_step_indicators"):
            self._refresh_step_indicators()
        return str(payload.get("name") or profile_file.stem)

    def apply_workflow_preset(self, preset_key):
        """Apply a built-in non-measured workflow preset (never fabricates K, T, I0, or d)."""
        presets = {
            "iso_2d": {
                "name_key": "preset_iso_2d",
                "t2_mode_full": True,
                "t2_mode_sector": False,
                "t2_mode_chi": False,
                "t2_error_model": "azimuthal",
                "t2_output_format": "tsv",
                "t2_export_cal2d": False,
                "solid_angle": True,
                "tab": "tab2",
            },
            "aniso_2d": {
                "name_key": "preset_aniso_2d",
                "t2_mode_full": True,
                "t2_mode_sector": True,
                "t2_mode_chi": True,
                "t2_error_model": "azimuthal",
                "t2_output_format": "tsv",
                "t2_export_cal2d": False,
                "solid_angle": True,
                "tab": "tab2",
            },
            "cal2d_pkg": {
                "name_key": "preset_cal2d_pkg",
                "t2_mode_full": True,
                "t2_mode_sector": False,
                "t2_mode_chi": False,
                "t2_error_model": "azimuthal",
                "t2_output_format": "tsv",
                "t2_export_cal2d": True,
                "t2_cal2d_dtype": "float32",
                "t2_cal2d_apply_flat": True,
                "solid_angle": True,
                "tab": "tab2",
            },
            "ext_1d": {
                "name_key": "preset_ext_1d",
                "t3_corr_mode": "k_over_d",
                "t3_x_mode": "auto",
                "t3_output_format": "tsv",
                "tab": "tab3",
            },
        }
        spec = presets.get(preset_key)
        if spec is None:
            raise ValueError(f"Unknown workflow preset: {preset_key!r}")
        if "solid_angle" in spec:
            self.global_vars["apply_solid_angle"].set(bool(spec["solid_angle"]))
        for attr in (
            "t2_mode_full",
            "t2_mode_sector",
            "t2_mode_chi",
            "t2_error_model",
            "t2_output_format",
            "t2_export_cal2d",
            "t2_cal2d_dtype",
            "t2_cal2d_apply_flat",
            "t3_corr_mode",
            "t3_x_mode",
            "t3_output_format",
        ):
            if attr in spec and hasattr(self, attr):
                getattr(self, attr).set(spec[attr])
        if hasattr(self, "_refresh_output_format_combos"):
            self._refresh_output_format_combos()
        if hasattr(self, "nb") and hasattr(self, spec["tab"]):
            self.nb.select(getattr(self, spec["tab"]))
        if hasattr(self, "_refresh_step_indicators"):
            self._refresh_step_indicators()
        label = self.tr(spec["name_key"])
        self.report(self.tr("profile_preset_applied").format(name=label))
        return label
