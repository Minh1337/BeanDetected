"""OpenCV-based dry bean segmentation and 16-shape-feature extraction (Koklu & Ozkan, 2020).

Supports BOTH:
1. Isolated beans on a uniform dark or light background (Otsu thresholding + morphology).
2. Dense piles of touching/overlapping beans (Adaptive seam enhancement + Distance Transform + Watershed).

Important scientific note on domain compatibility:
- In the UCI Dry Bean Dataset, images were captured with a calibrated fixed-distance high-resolution
  imaging chamber, producing raw pixel areas roughly in [20,420 .. 254,616] px^2.
- 8 size-dependent features (Area, Perimeter, MajorAxisLength, MinorAxisLength, ConvexArea,
  EquivDiameter, ShapeFactor1, ShapeFactor2) depend directly on image resolution / camera distance.
- 8 scale-invariant features (AspectRation, Eccentricity, Extent, Solidity, roundness, Compactness,
  ShapeFactor3, ShapeFactor4) remain invariant across uniform scaling.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


FEATURE_ORDER: List[str] = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
]


@dataclass
class ExtractedBean:
    """Container for a single segmented bean and its 16 extracted geometric features."""

    bean_id: int
    contour: np.ndarray
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    centroid: Tuple[int, int]
    features: Dict[str, float]
    feature_vector: np.ndarray
    raw_area: float
    scale_warning: bool


class BeanImageFeatureExtractor:
    """Segment individual dry bean grains (isolated or touching) and extract 16 UCI-compatible features."""

    UCI_MIN_AREA: float = 20000.0
    UCI_MAX_AREA: float = 260000.0

    def __init__(
        self,
        min_contour_area: int = 200,
        background_mode: str = "auto",
        separate_touching: Optional[bool] = None,
        watershed_peak_ratio: float = 0.38,
        min_solidity: float = 0.72,
        blur_ksize: int = 5,
        morph_ksize: int = 3,
        pixel_scale_factor: float = 1.0,
    ) -> None:
        """Initialize OpenCV bean extractor.

        Args:
            min_contour_area: Minimum raw contour area (px^2) to keep.
            background_mode: 'auto', 'dark' (bright beans on dark bg/crevices), or 'light' (dark beans on light bg).
            separate_touching: True to apply Distance Transform + Watershed; False for standard contours;
                None (auto) enables Watershed automatically when touching/dense beans are detected.
            watershed_peak_ratio: Relative distance-transform peak threshold in (0.15, 0.85) controlling
                how aggressively touching beans are split.
            min_solidity: Filter out irregular thin shadow crevices (real beans are roughly convex, solidity >= 0.72).
            blur_ksize: Odd Gaussian blur kernel size.
            morph_ksize: Odd morphological kernel size.
            pixel_scale_factor: Linear calibration multiplier applied to lengths (Area scales by factor^2).
        """
        self.min_contour_area = int(min_contour_area)
        self.background_mode = background_mode
        self.separate_touching = separate_touching
        self.watershed_peak_ratio = float(np.clip(watershed_peak_ratio, 0.15, 0.85))
        self.min_solidity = float(min_solidity)
        self.blur_ksize = int(blur_ksize) | 1
        self.morph_ksize = int(morph_ksize) | 1
        self.pixel_scale_factor = float(pixel_scale_factor)

        self.last_detected_mode_: str = ""
        self.last_used_watershed_: bool = False

    def _detect_polarity_and_density(self, blurred: np.ndarray) -> Tuple[bool, bool]:
        """Determine (is_light_bg, is_dense_pile) robustly even when beans touch image borders.

        Why naive border-median fails on dense piles of white beans:
        When bright beans fill the entire frame up to the edges, the image border is mostly bright
        white beans (median > 127) with high intensity variance from dark crevices! Treating that
        as a 'light background' inverts the mask and segments the dark gaps instead of the beans.
        """
        border = np.concatenate(
            [blurred[0, :], blurred[-1, :], blurred[:, 0], blurred[:, -1]]
        ).astype(np.float64)
        border_median = float(np.median(border))
        border_std = float(np.std(border))

        # Check Otsu foreground fraction (bright pixels)
        otsu_t, otsu_bright = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        bright_ratio = float(np.mean(otsu_bright > 0))

        # Uniform background check: clean studio/table border has low intensity variance
        border_is_uniform = border_std < 26.0

        if self.background_mode == "dark":
            is_light_bg = False
            is_dense_pile = (not border_is_uniform) or (bright_ratio > 0.55)
        elif self.background_mode == "light":
            is_light_bg = True
            is_dense_pile = (not border_is_uniform) or ((1.0 - bright_ratio) > 0.55)
        else:
            # Smart auto detection
            if border_is_uniform:
                is_light_bg = border_median > 127.0
                fg_ratio = (1.0 - bright_ratio) if is_light_bg else bright_ratio
                is_dense_pile = fg_ratio > 0.55
            else:
                # Textured/non-uniform border => likely dense pile of touching beans filling frame!
                # In a packed pile, beans occupy >50% of area while crevices/shadows occupy <50%.
                if bright_ratio >= 0.50:
                    # Bright beans with dark crevices between them
                    is_light_bg = False
                else:
                    # Dark beans with bright gaps between them
                    is_light_bg = True
                is_dense_pile = True

        # Check whether the global Otsu foreground contains touching beans:
        # Either concave touching clusters (solidity < 0.94) OR elongated chains (bbox/ellipse ratio > 2.6)
        # OR a connected component with multiple distinct Distance Transform peaks.
        fg_otsu = cv2.bitwise_not(otsu_bright) if is_light_bg else otsu_bright
        cnts_probe, _ = cv2.findContours(fg_otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        has_touching_clusters = False
        for c in cnts_probe:
            a = float(cv2.contourArea(c))
            if a < max(self.min_contour_area, 150):
                continue
            ha = float(cv2.contourArea(cv2.convexHull(c)))
            if ha > 0 and (a / ha) < 0.94:
                has_touching_clusters = True
                break
            if len(c) >= 5:
                (_, _), (ax1, ax2), _ = cv2.fitEllipse(c)
                if min(ax1, ax2) > 1.0 and (max(ax1, ax2) / min(ax1, ax2)) > 2.6:
                    has_touching_clusters = True
                    break

        is_dense_pile = is_dense_pile or has_touching_clusters
        return is_light_bg, is_dense_pile

    @staticmethod
    def _extract_bean_luminance(image_bgr: np.ndarray) -> np.ndarray:
        """Build speckle-tolerant luminance map: preserves reddish/purple shell markings (e.g., BARBUNYA)
        while keeping neutral dark crevices between beans dark.

        In BGR images, reddish/maroon mottling on Barbunya shells has much higher Red intensity than
        neutral dark shadows/crevices. Using max(Gray, Red) keeps speckles bright inside the bean body.
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        red = image_bgr[:, :, 2]
        return cv2.max(gray, red)

    def _build_foreground_mask(
        self, image_bgr: np.ndarray, is_light_bg: bool, is_dense_pile: bool
    ) -> np.ndarray:
        """Build clean binary foreground mask (255 = bean pixels, 0 = background/crevices)."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if is_light_bg else self._extract_bean_luminance(image_bgr)
        h, w = gray.shape[:2]
        blurred = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)

        # Standard global Otsu threshold
        thresh_flag = (
            (cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
            if is_light_bg
            else (cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        )
        _, binary_otsu = cv2.threshold(blurred, 0, 255, thresh_flag)

        if is_dense_pile:
            # Enhance local crevice contrast using CLAHE + Adaptive Threshold to open seams between touching beans
            clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
            enhanced = clahe.apply(blurred)
            block = max(15, (min(h, w) // 7) | 1)
            adapt_type = cv2.THRESH_BINARY_INV if is_light_bg else cv2.THRESH_BINARY
            binary_adapt = cv2.adaptiveThreshold(
                enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, adapt_type, block, 4
            )
            # Combine global Otsu + local adaptive seams so bright bean interiors stay solid while dark seams separate
            binary = cv2.bitwise_and(binary_otsu, binary_adapt)
        else:
            binary = binary_otsu

        k_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.morph_ksize, self.morph_ksize)
        )
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open, iterations=1)
        # Fill internal holes strictly inside each contour (never bridges narrow gaps between adjacent beans!)
        ext_cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(cleaned)
        cv2.drawContours(filled, ext_cnts, -1, 255, thickness=cv2.FILLED)
        return filled

    def _separate_with_watershed(
        self, image_bgr: np.ndarray, binary_mask: np.ndarray
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Split touching beans using Euclidean Distance Transform local maxima + OpenCV Watershed."""
        h, w = binary_mask.shape[:2]
        dist = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)
        if float(dist.max()) <= 0.0:
            return binary_mask, []

        # Smooth distance map to avoid multiple seeds inside a single elongated bean
        sigma = max(1.2, min(h, w) / 140.0)
        dist_smooth = cv2.GaussianBlur(dist, (0, 0), sigmaX=sigma, sigmaY=sigma)

        # Find local peaks in smoothed distance transform
        peak_win = max(7, int(round(min(h, w) / 22.0)) | 1)
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (peak_win, peak_win))
        local_max = (dist_smooth == cv2.dilate(dist_smooth, dil_kernel)) & (
            dist_smooth >= self.watershed_peak_ratio * float(dist_smooth.max())
        )
        # Also keep isolated components that are smaller than the global distance peak
        num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        sure_fg = np.zeros_like(binary_mask)
        sure_fg[local_max] = 255

        for cc_id in range(1, num_cc):
            cc_area = int(cc_stats[cc_id, cv2.CC_STAT_AREA])
            if cc_area < self.min_contour_area:
                continue
            cc_mask = cc_labels == cc_id
            if not np.any(sure_fg[cc_mask] > 0):
                # Component had no global peak; seed it at its own distance maximum
                local_d = np.where(cc_mask, dist_smooth, 0.0)
                max_val = float(local_d.max())
                if max_val > 1.5:
                    sure_fg[local_d >= 0.85 * max_val] = 255

        # Slightly dilate seed points so watershed basins start cleanly
        seed_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        sure_fg = cv2.dilate(sure_fg, seed_kernel, iterations=1)
        sure_fg = cv2.bitwise_and(sure_fg, binary_mask)

        sure_bg = cv2.dilate(binary_mask, seed_kernel, iterations=2)
        unknown = cv2.subtract(sure_bg, sure_fg)

        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1  # Background becomes 1; seeds become 2..N+1
        markers[unknown == 255] = 0

        ws_img = image_bgr.copy()
        markers = cv2.watershed(ws_img, markers)

        # Build clean separated visualization mask (0 on watershed boundaries)
        sep_mask = np.zeros_like(binary_mask)
        contours_out: List[np.ndarray] = []

        # Per-basin closing kernel (applied independently per separated bean so speckles at boundary
        # don't carve notches into Solidity/roundness, while NEVER merging adjacent beans!)
        basin_close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        for label_id in range(2, int(markers.max()) + 1):
            region = (markers == label_id).astype(np.uint8) * 255
            # Intersect with original foreground mask so background isn't pulled in
            region = cv2.bitwise_and(region, binary_mask)
            area_px = int(np.count_nonzero(region))
            if area_px < self.min_contour_area:
                continue
            region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, basin_close_k, iterations=1)
            cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            if len(cnt) < 5 or cv2.contourArea(cnt) < self.min_contour_area:
                continue
            contours_out.append(cnt)
            cv2.drawContours(sep_mask, [cnt], -1, 255, thickness=cv2.FILLED)
            cv2.drawContours(sep_mask, [cnt], -1, 0, thickness=1)  # Visual separation line

        return sep_mask, contours_out

    def segment_beans(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Preprocess image, auto-detect polarity/density, and segment individual bean contours."""
        lum = self._extract_bean_luminance(image_bgr)
        blurred = cv2.GaussianBlur(lum, (self.blur_ksize, self.blur_ksize), 0)

        is_light_bg, is_dense_pile = self._detect_polarity_and_density(blurred)
        use_watershed = is_dense_pile if self.separate_touching is None else bool(self.separate_touching)

        self.last_detected_mode_ = (
            ("Nền sáng / hạt tối" if is_light_bg else "Nền tối / hạt sáng")
            + (" (xếp dày – Watershed)" if use_watershed else " (hạt rời – Otsu)")
        )
        self.last_used_watershed_ = use_watershed

        cleaned = self._build_foreground_mask(image_bgr, is_light_bg, is_dense_pile)

        if use_watershed:
            vis_mask, raw_contours = self._separate_with_watershed(image_bgr, cleaned)
        else:
            vis_mask = cleaned
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            raw_contours = [
                c for c in contours if cv2.contourArea(c) >= self.min_contour_area and len(c) >= 5
            ]

        # Geometric sanity filter: discard thin concave shadow cracks or extreme noise slivers
        valid_contours: List[np.ndarray] = []
        for c in raw_contours:
            area = float(cv2.contourArea(c))
            if area < self.min_contour_area:
                continue
            hull_area = float(cv2.contourArea(cv2.convexHull(c)))
            solidity = area / max(hull_area, 1.0)
            if solidity < self.min_solidity:
                continue
            valid_contours.append(c)

        # Sort top-to-bottom, left-to-right for deterministic numbering
        h_img = image_bgr.shape[0]
        row_band = max(30, h_img // 10)
        valid_contours.sort(key=lambda c: (cv2.boundingRect(c)[1] // row_band, cv2.boundingRect(c)[0]))
        return vis_mask, valid_contours

    @staticmethod
    def _axes_from_central_moments(mask_roi: np.ndarray) -> Tuple[float, float]:
        """Compute equivalent-ellipse MajorAxisLength (L) and MinorAxisLength (l) via 2nd central moments."""
        m = cv2.moments(mask_roi, binaryImage=True)
        m00 = max(m["m00"], 1.0)
        mu20 = m["mu20"] / m00
        mu02 = m["mu02"] / m00
        mu11 = m["mu11"] / m00
        common = float(np.sqrt((mu20 - mu02) ** 2 + 4.0 * (mu11 ** 2)))
        major = float(2.0 * np.sqrt(2.0) * np.sqrt(max(mu20 + mu02 + common, 1e-9)))
        minor = float(2.0 * np.sqrt(2.0) * np.sqrt(max(mu20 + mu02 - common, 1e-9)))
        if minor > major:
            major, minor = minor, major
        return major, max(minor, 1e-6)

    def extract_from_image(
        self, image_bgr: np.ndarray
    ) -> Tuple[np.ndarray, List[ExtractedBean]]:
        """Segment image and compute 16 geometric features (with verified SF2 = A / L^3) for every bean."""
        binary_mask, contours = self.segment_beans(image_bgr)
        s = self.pixel_scale_factor
        s2 = s * s

        beans: List[ExtractedBean] = []
        for idx, cnt in enumerate(contours, start=1):
            x, y, w, h = cv2.boundingRect(cnt)
            roi_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
            shifted_cnt = cnt - np.array([[[x - 2, y - 2]]])
            cv2.drawContours(roi_mask, [shifted_cnt], -1, 255, thickness=cv2.FILLED)

            raw_area = float(np.count_nonzero(roi_mask))
            raw_perimeter = float(cv2.arcLength(cnt, True))
            hull = cv2.convexHull(cnt)
            hull_mask = np.zeros_like(roi_mask)
            shifted_hull = hull - np.array([[[x - 2, y - 2]]])
            cv2.drawContours(hull_mask, [shifted_hull], -1, 255, thickness=cv2.FILLED)
            raw_convex_area = float(max(np.count_nonzero(hull_mask), raw_area))

            raw_L, raw_l = self._axes_from_central_moments(roi_mask)

            # Apply optional physical-to-UCI pixel calibration scaling factor
            A = raw_area * s2
            P = max(raw_perimeter * s, 1e-6)
            L = max(raw_L * s, 1e-6)
            l = max(raw_l * s, 1e-6)
            C = max(raw_convex_area * s2, A)
            bbox_area = max(float(w * h) * s2, A)

            K = L / l
            Ec = float(np.sqrt(max(0.0, 1.0 - (l / L) ** 2)))
            Ed = float(np.sqrt(4.0 * A / np.pi))
            Ex = A / bbox_area
            S = A / C
            R = float((4.0 * np.pi * A) / (P * P))
            CO = Ed / L
            SF1 = L / A
            SF2 = A / (L ** 3)  # Numerically verified on UCI dataset to ~1e-16
            SF3 = float((4.0 * A) / (np.pi * L * L))
            SF4 = float((4.0 * A) / (np.pi * L * l))

            feat_dict = {
                "Area": A,
                "Perimeter": P,
                "MajorAxisLength": L,
                "MinorAxisLength": l,
                "AspectRation": K,
                "Eccentricity": Ec,
                "ConvexArea": C,
                "EquivDiameter": Ed,
                "Extent": Ex,
                "Solidity": S,
                "roundness": R,
                "Compactness": CO,
                "ShapeFactor1": SF1,
                "ShapeFactor2": SF2,
                "ShapeFactor3": SF3,
                "ShapeFactor4": SF4,
            }
            vec = np.array([feat_dict[name] for name in FEATURE_ORDER], dtype=np.float64)

            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = x + w // 2, y + h // 2

            scale_warning = not (self.UCI_MIN_AREA <= A <= self.UCI_MAX_AREA)
            beans.append(
                ExtractedBean(
                    bean_id=idx,
                    contour=cnt,
                    bbox=(x, y, w, h),
                    centroid=(cx, cy),
                    features=feat_dict,
                    feature_vector=vec,
                    raw_area=raw_area,
                    scale_warning=scale_warning,
                )
            )

        return binary_mask, beans

    @staticmethod
    def annotate_image(
        image_bgr: np.ndarray,
        beans: List[ExtractedBean],
        predicted_labels: List[str],
        confidences: Optional[List[float]] = None,
        compact_labels: Optional[bool] = None,
    ) -> np.ndarray:
        """Draw clean contours and readable labels (auto-compact badges when many beans are detected)."""
        annotated = image_bgr.copy()
        h_img, w_img = annotated.shape[:2]

        # Upscale small web thumbnails (>= 700px wide) solely for crisp vector label rendering
        draw_scale = 1.0
        if w_img < 720:
            draw_scale = 720.0 / float(w_img)
            annotated = cv2.resize(
                annotated,
                (int(round(w_img * draw_scale)), int(round(h_img * draw_scale))),
                interpolation=cv2.INTER_CUBIC,
            )

        color_palette = {
            "BARBUNYA": (245, 135, 66),   # BGR
            "BOMBAY": (83, 168, 52),
            "CALI": (5, 188, 251),
            "DERMASON": (53, 67, 234),
            "HOROZ": (188, 71, 171),
            "SEKER": (193, 172, 0),
            "SIRA": (67, 112, 255),
        }

        use_compact = (len(beans) > 12) if compact_labels is None else bool(compact_labels)

        for idx, (bean, label) in enumerate(zip(beans, predicted_labels)):
            color = color_palette.get(label, (0, 200, 0))
            cnt_s = np.round(bean.contour * draw_scale).astype(np.int32)
            cv2.drawContours(annotated, [cnt_s], -1, color, 2, cv2.LINE_AA)

            cx = int(round(bean.centroid[0] * draw_scale))
            cy = int(round(bean.centroid[1] * draw_scale))

            if use_compact:
                # Crisp numbered pill centered inside each bean -> zero label clutter!
                text = f"#{bean.bean_id}"
                font_scale = 0.42
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                pad_x, pad_y = 4, 3
                x1, y1 = max(2, cx - tw // 2 - pad_x), max(2, cy - th // 2 - pad_y)
                x2, y2 = min(annotated.shape[1] - 2, x1 + tw + 2 * pad_x), min(annotated.shape[0] - 2, y1 + th + 2 * pad_y)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, -1)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 255, 255), 1)
                cv2.putText(
                    annotated,
                    text,
                    (x1 + pad_x, y2 - pad_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            else:
                x, y, w, h = [int(round(v * draw_scale)) for v in bean.bbox]
                cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
                conf_txt = f" {confidences[idx]*100:.0f}%" if confidences is not None else ""
                text = f"#{bean.bean_id} {label}{conf_txt}"
                font_scale = 0.52
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                ty = max(th + 8, y - 5)
                cv2.rectangle(annotated, (x, ty - th - 5), (x + tw + 6, ty + 3), color, -1)
                cv2.putText(
                    annotated,
                    text,
                    (x + 3, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        # Add clean color legend bar at bottom when compact mode is active
        if use_compact and predicted_labels:
            present = sorted(set(predicted_labels))
            bar_h = 34
            legend_bar = np.full((bar_h, annotated.shape[1], 3), (24, 28, 38), dtype=np.uint8)
            cursor_x = 12
            for lbl in present:
                col = color_palette.get(lbl, (0, 200, 0))
                cnt_l = predicted_labels.count(lbl)
                tag = f"{lbl} ({cnt_l})"
                cv2.rectangle(legend_bar, (cursor_x, 9), (cursor_x + 14, 23), col, -1)
                cv2.putText(
                    legend_bar,
                    tag,
                    (cursor_x + 20, 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (240, 244, 248),
                    1,
                    cv2.LINE_AA,
                )
                (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
                cursor_x += tw + 38
                if cursor_x > annotated.shape[1] - 90:
                    break
            annotated = np.vstack([annotated, legend_bar])

        return annotated


def generate_synthetic_demo_image(
    class_means_dict: Dict[str, Dict[str, float]],
    output_path: Optional[str] = None,
    scale_down: float = 0.5,
) -> Tuple[np.ndarray, float]:
    """Generate a calibrated synthetic multi-bean test image from class mean dimensions."""
    canvas = np.full((900, 1400, 3), (28, 34, 46), dtype=np.uint8)
    positions = [
        ("BOMBAY", (240, 260), 15),
        ("BARBUNYA", (620, 250), -20),
        ("CALI", (980, 260), 25),
        ("HOROZ", (1230, 260), -35),
        ("SEKER", (280, 640), 10),
        ("SIRA", (680, 640), -12),
        ("DERMASON", (1050, 640), 18),
    ]
    for cname, center, angle in positions:
        if cname not in class_means_dict:
            continue
        L = float(class_means_dict[cname]["MajorAxisLength"]) * scale_down
        l = float(class_means_dict[cname]["MinorAxisLength"]) * scale_down
        axes = (max(8, int(round(L / 2.0))), max(6, int(round(l / 2.0))))
        cv2.ellipse(canvas, center, axes, angle, 0, 360, (238, 232, 220), -1, cv2.LINE_AA)

    if output_path is not None:
        cv2.imwrite(output_path, canvas)
    return canvas, float(1.0 / scale_down)
