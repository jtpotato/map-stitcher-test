#!/usr/bin/env python3
"""Stitch an ordered folder of map captures into one image.

The command-line workflow lives at the bottom of this file. The functions
above it are arranged in the order that the images pass through the
registration and composition pipeline.
"""

import argparse
import sys
from pathlib import Path


IMAGE_SUFFIXES = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}
MAX_REMAP_DIMENSION = 32766


# Pairwise registration
def estimate_transform_edges(
    cv2,
    np,
    images,
    registration_megapix,
    confidence,
    neighbor_window,
    transform_model,
):
    """Find trustworthy pairwise alignments between nearby captures.

    Each returned edge is ``(source, destination, transform, score)``. The
    transform maps coordinates in the source image into the destination
    image. Only image pairs within ``neighbor_window`` positions in the
    ordered capture list are compared, including pairs across its endpoints.
    """
    features = []
    scales = []
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.01)
    for image in images:
        height, width = image.shape[:2]
        scale = (
            1.0
            if registration_megapix == -1
            else min(
                1.0,
                (registration_megapix * 1_000_000 / (height * width)) ** 0.5,
            )
        )
        feature_image = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        gray = cv2.cvtColor(feature_image, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = sift.detectAndCompute(gray, None)
        features.append(
            (keypoints, descriptors, gray.shape[1], gray.shape[0])
        )
        scales.append(scale)

    matcher = cv2.FlannBasedMatcher(
        dict(algorithm=1, trees=4),
        dict(checks=40),
    )
    candidate_pairs = set()
    image_count = len(images)
    for index in range(image_count):
        for offset in range(1, min(neighbor_window, image_count - 1) + 1):
            candidate_pairs.add(
                tuple(sorted((index, (index + offset) % image_count)))
            )

    edges = []
    for source_index, destination_index in sorted(candidate_pairs):
        (
            source_keypoints,
            source_descriptors,
            source_width,
            source_height,
        ) = features[source_index]
        (
            destination_keypoints,
            destination_descriptors,
            destination_width,
            destination_height,
        ) = features[destination_index]
        if source_descriptors is None or destination_descriptors is None:
            continue

        matches = matcher.knnMatch(
            source_descriptors,
            destination_descriptors,
            k=2,
        )
        good_matches = [
            pair[0]
            for pair in matches
            if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance
        ]
        if len(good_matches) < 12:
            continue

        source_points = np.float32(
            [source_keypoints[match.queryIdx].pt for match in good_matches]
        )
        destination_points = np.float32(
            [
                destination_keypoints[match.trainIdx].pt
                for match in good_matches
            ]
        )
        if transform_model == "homography":
            matrix, inlier_mask = cv2.findHomography(
                source_points,
                destination_points,
                cv2.RANSAC,
                2.0,
                maxIters=3000,
                confidence=0.995,
            )
            if matrix is None or abs(matrix[2, 2]) < 1e-8:
                continue
            matrix = matrix / matrix[2, 2]
        else:
            affine, inlier_mask = cv2.estimateAffine2D(
                source_points,
                destination_points,
                method=cv2.RANSAC,
                ransacReprojThreshold=2.0,
                maxIters=2000,
                confidence=0.995,
                refineIters=10,
            )
            if affine is None:
                continue
            matrix = np.eye(3, dtype=np.float64)
            matrix[:2] = affine
        if inlier_mask is None or not np.isfinite(matrix).all():
            continue

        inliers = inlier_mask.ravel().astype(bool)
        inlier_count = int(inliers.sum())
        inlier_ratio = inlier_count / len(good_matches)
        if inlier_count < 20 or inlier_ratio < confidence:
            continue

        source_corners = np.float32(
            [[
                [0, 0],
                [source_width - 1, 0],
                [source_width - 1, source_height - 1],
                [0, source_height - 1],
            ]]
        )
        destination_bounds = np.float32(
            [
                [0, 0],
                [destination_width - 1, 0],
                [destination_width - 1, destination_height - 1],
                [0, destination_height - 1],
            ]
        )
        projected_corners = cv2.perspectiveTransform(
            source_corners,
            matrix,
        )[0]
        if not np.isfinite(projected_corners).all():
            continue
        projected_area = cv2.contourArea(
            projected_corners.astype(np.float32)
        )
        source_area = source_width * source_height
        if not 0.5 <= projected_area / source_area <= 2.0:
            continue
        try:
            overlap_area, _ = cv2.intersectConvexConvex(
                projected_corners.astype(np.float32),
                destination_bounds,
            )
        except cv2.error:
            continue
        smaller_area = min(
            source_area,
            destination_width * destination_height,
        )
        overlap_ratio = overlap_area / smaller_area
        inlier_hull = cv2.convexHull(source_points[inliers])
        inlier_coverage = cv2.contourArea(inlier_hull) / (
            source_width * source_height
        )
        if overlap_ratio < 0.08 or inlier_coverage < 0.03:
            continue

        source_scale = np.diag(
            [scales[source_index], scales[source_index], 1.0]
        )
        destination_scale = np.diag(
            [scales[destination_index], scales[destination_index], 1.0]
        )
        image_transform = (
            np.linalg.inv(destination_scale)
            @ matrix
            @ source_scale
        )
        image_transform /= image_transform[2, 2]
        score = inlier_count * inlier_ratio * overlap_ratio
        edges.append(
            (source_index, destination_index, image_transform, score)
        )

    return edges


# Global placement
def maximum_spanning_tree(np, image_count, edges):
    """Place the strongest connected group of images using a spanning tree.

    The strongest edge is considered first; weaker edges that would close a
    cycle are left out. A tree gives every included image one unambiguous path
    back to the root image.
    """
    parents = list(range(image_count))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    selected_edges = []
    for edge in sorted(edges, key=lambda item: item[3], reverse=True):
        source_index, destination_index = edge[:2]
        source_root = find(source_index)
        destination_root = find(destination_index)
        if source_root != destination_root:
            parents[destination_root] = source_root
            selected_edges.append(edge)

    components = {}
    for index in range(image_count):
        components.setdefault(find(index), []).append(index)
    component = max(components.values(), key=len)
    if len(component) < 2:
        return {}, component

    adjacency = {index: [] for index in component}
    for source_index, destination_index, transform, _ in selected_edges:
        if source_index not in adjacency or destination_index not in adjacency:
            continue
        adjacency[source_index].append(
            (destination_index, np.linalg.inv(transform))
        )
        adjacency[destination_index].append((source_index, transform))

    root = 0 if 0 in component else component[0]
    transforms = {root: np.eye(3, dtype=np.float64)}
    pending = [root]
    while pending:
        source_index = pending.pop()
        for destination_index, relative_transform in adjacency[source_index]:
            if destination_index in transforms:
                continue
            transforms[destination_index] = (
                transforms[source_index] @ relative_transform
            )
            pending.append(destination_index)

    return transforms, component


# Rendering and blending
def compose_mosaic(
    cv2,
    np,
    images,
    transforms,
    max_output_megapix,
    blend_mode,
):
    """Warp the registered images onto a bounded canvas and blend them.

    The multiband mode first compensates for exposure differences, then finds
    seams and blends overlapping image regions at several spatial scales.
    Other modes use distance-from-edge weights or choose the sharpest tile.
    """
    transformed_corners = []
    for index, image in enumerate(images):
        height, width = image.shape[:2]
        corners = np.float32(
            [[
                [0, 0],
                [width - 1, 0],
                [width - 1, height - 1],
                [0, height - 1],
            ]]
        )
        transformed_corners.extend(
            cv2.perspectiveTransform(corners, transforms[index]).reshape(-1, 2)
        )

    transformed_corners = np.asarray(transformed_corners)
    minimum = np.floor(transformed_corners.min(axis=0))
    maximum = np.ceil(transformed_corners.max(axis=0))
    original_width, original_height = maximum - minimum + 1
    scale = min(
        1.0,
        MAX_REMAP_DIMENSION / max(original_width, original_height),
    )
    if max_output_megapix != -1:
        output_budget = max_output_megapix * 1_000_000
        scale = min(
            scale,
            (output_budget / (original_width * original_height)) ** 0.5,
        )

    canvas_width = max(1, int(np.ceil(original_width * scale)))
    canvas_height = max(1, int(np.ceil(original_height * scale)))
    output_transform = np.array(
        [
            [scale, 0.0, -minimum[0] * scale],
            [0.0, scale, -minimum[1] * scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    if blend_mode in ("feather", "weighted"):
        accumulator = np.zeros((canvas_height, canvas_width, 3), dtype=np.float32)
        weight_sum = np.zeros((canvas_height, canvas_width), dtype=np.float32)
    elif blend_mode == "sharpest":
        stitched = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
        best_weight = np.zeros((canvas_height, canvas_width), dtype=np.float32)
    else:
        warped_images = []
        warped_masks = []
        warped_corners = []

    for index, image in enumerate(images):
        transform = output_transform @ transforms[index]
        height, width = image.shape[:2]
        corners = np.float32(
            [[
                [0, 0],
                [width - 1, 0],
                [width - 1, height - 1],
                [0, height - 1],
            ]]
        )
        projected = cv2.perspectiveTransform(corners, transform).reshape(-1, 2)
        x0, y0 = np.floor(projected.min(axis=0)).astype(int)
        x1, y1 = np.ceil(projected.max(axis=0)).astype(int) + 1
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(canvas_width, x1)
        y1 = min(canvas_height, y1)
        region_width, region_height = x1 - x0, y1 - y0
        if (
            region_width <= 0
            or region_height <= 0
            or region_width > MAX_REMAP_DIMENSION
            or region_height > MAX_REMAP_DIMENSION
        ):
            raise ValueError(
                "transformed image {} exceeds OpenCV's remap size limit".format(
                    index + 1
                )
            )

        local_transform = np.array(
            [
                [1.0, 0.0, -x0],
                [0.0, 1.0, -y0],
                [0.0, 0.0, 1.0],
            ]
        ) @ transform
        region_size = (region_width, region_height)
        warped = cv2.warpPerspective(
            image,
            local_transform,
            region_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        mask = cv2.warpPerspective(
            np.full((height, width), 255, dtype=np.uint8),
            local_transform,
            region_size,
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        if blend_mode == "multiband":
            warped_images.append(warped)
            warped_masks.append(mask)
            warped_corners.append((x0, y0))
            continue

        padded_mask = cv2.copyMakeBorder(
            mask,
            1,
            1,
            1,
            1,
            cv2.BORDER_CONSTANT,
            value=0,
        )
        weights = cv2.distanceTransform(
            padded_mask,
            cv2.DIST_L2,
            3,
        )[1:-1, 1:-1]
        weights *= mask > 0
        if blend_mode == "weighted":
            weights *= weights
        if blend_mode in ("feather", "weighted"):
            accumulator[y0:y1, x0:x1] += warped.astype(
                np.float32
            ) * weights[:, :, None]
            weight_sum[y0:y1, x0:x1] += weights
        else:
            region_weights = best_weight[y0:y1, x0:x1]
            replace = weights > region_weights
            stitched_region = stitched[y0:y1, x0:x1]
            stitched_region[replace] = warped[replace]
            region_weights[replace] = weights[replace]

    if blend_mode == "multiband":
        compensator = cv2.detail.ExposureCompensator_createDefault(
            cv2.detail.ExposureCompensator_GAIN
        )
        compensator.feed(warped_corners, warped_images, warped_masks)
        for index, (image, mask, corner) in enumerate(
            zip(warped_images, warped_masks, warped_corners)
        ):
            warped_images[index] = compensator.apply(
                index,
                corner,
                image,
                mask,
            )

        seam_scale = min(1.0, 1200 / max(canvas_width, canvas_height))
        seam_images = []
        seam_masks = []
        seam_corners = []
        for image, mask, (x, y) in zip(
            warped_images,
            warped_masks,
            warped_corners,
        ):
            small_size = (
                max(1, round(image.shape[1] * seam_scale)),
                max(1, round(image.shape[0] * seam_scale)),
            )
            seam_images.append(
                cv2.UMat(
                    cv2.resize(
                        image,
                        small_size,
                        interpolation=cv2.INTER_AREA,
                    ).astype(np.float32)
                )
            )
            seam_masks.append(
                cv2.UMat(
                    cv2.resize(
                        mask,
                        small_size,
                        interpolation=cv2.INTER_NEAREST,
                    )
                )
            )
            seam_corners.append((round(x * seam_scale), round(y * seam_scale)))

        cv2.detail.GraphCutSeamFinder("COST_COLOR").find(
            seam_images,
            seam_corners,
            seam_masks,
        )
        blender = cv2.detail_MultiBandBlender()
        blender.setNumBands(5)
        blender.prepare((0, 0, canvas_width, canvas_height))
        seam_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        for image, original_mask, corner, seam_mask in zip(
            warped_images,
            warped_masks,
            warped_corners,
            seam_masks,
        ):
            mask = cv2.resize(
                seam_mask.get(),
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            mask = cv2.dilate(mask, seam_kernel)
            mask = cv2.bitwise_and(mask, original_mask)
            blender.feed(image.astype(np.int16), mask, corner)
        blended, blended_mask = blender.blend(None, None)
        stitched = np.clip(blended, 0, 255).astype(np.uint8)
        stitched[blended_mask == 0] = 0
    elif blend_mode in ("feather", "weighted"):
        stitched = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
        for y0 in range(0, canvas_height, 512):
            y1 = min(canvas_height, y0 + 512)
            block_weights = weight_sum[y0:y1]
            valid = block_weights > 0
            block = accumulator[y0:y1]
            stitched[y0:y1][valid] = np.clip(
                block[valid] / block_weights[valid, None],
                0,
                255,
            ).astype(np.uint8)

    return stitched


def read_scaled_image(cv2, path, scale):
    """Read an image, reducing it only when the shared input budget requires."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("could not read image: {}".format(path))
    if scale < 1:
        height, width = image.shape[:2]
        image = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return image


def create_argument_parser():
    """Create the command-line parser and describe its supported options."""
    parser = argparse.ArgumentParser(
        description=(
            "Stitch ordered images into a map using OpenCV affine or "
            "projective transforms, not panorama camera rotation."
        )
    )
    parser.add_argument(
        "folder",
        type=Path,
        help="folder containing the images",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output image path (default: <folder>/stitched_map.png)",
    )
    parser.add_argument(
        "--registration-megapix",
        type=float,
        default=1.0,
        help=(
            "feature-matching megapixels per image; use -1 for full "
            "resolution (default: 1)"
        ),
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.3,
        help=(
            "minimum pair-match confidence; lower values accept weaker "
            "overlaps (default: 0.3)"
        ),
    )
    parser.add_argument(
        "--max-input-megapix",
        type=float,
        default=64,
        help=(
            "maximum total input megapixels held for stitching; use -1 for "
            "no limit (default: 64)"
        ),
    )
    parser.add_argument(
        "--max-output-megapix",
        type=float,
        default=16,
        help=(
            "maximum output panorama megapixels; use -1 for full "
            "resolution (default: 16)"
        ),
    )
    parser.add_argument(
        "--neighbor-window",
        type=int,
        default=5,
        help=(
            "maximum sequence distance to test for overlapping images, "
            "including end-to-start (default: 5)"
        ),
    )
    parser.add_argument(
        "--transform-model",
        choices=("homography", "affine"),
        default="homography",
        help=(
            "use homographies to correct perspective, or affine-only "
            "transforms (default: homography)"
        ),
    )
    parser.add_argument(
        "--blend-mode",
        choices=("multiband", "weighted", "sharpest", "feather"),
        default="multiband",
        help=(
            "multiband hides seams; weighted/sharpest favor detail; "
            "feather is smoothest (default: multiband)"
        ),
    )
    return parser


# Command-line entry point
def main(argv=None):
    """Validate options, load the folder, stitch the images, and save the map."""
    parser = create_argument_parser()
    args = parser.parse_args(argv)

    if args.registration_megapix != -1 and args.registration_megapix <= 0:
        parser.error("--registration-megapix must be positive or -1")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if args.max_input_megapix != -1 and args.max_input_megapix <= 0:
        parser.error("--max-input-megapix must be positive or -1")
    if args.max_output_megapix != -1 and args.max_output_megapix <= 0:
        parser.error("--max-output-megapix must be positive or -1")
    if args.neighbor_window < 1:
        parser.error("--neighbor-window must be at least 1")

    folder = args.folder.expanduser()
    if not folder.is_dir():
        parser.error(
            "folder does not exist or is not a directory: {}".format(folder)
        )

    output = (
        args.output.expanduser()
        if args.output
        else folder / "stitched_map.png"
    )
    output_resolved = output.resolve()
    image_paths = sorted(
        (
            path
            for path in folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_SUFFIXES
            and path.resolve() != output_resolved
        ),
        key=lambda path: path.name.lower(),
    )
    if len(image_paths) < 2:
        parser.error(
            "need at least two supported image files in {}".format(folder)
        )

    try:
        import cv2
        import numpy as np
    except ImportError:
        print(
            "OpenCV and NumPy are required. Install them with: "
            "python -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1
    image_sizes = []
    for path in image_paths:
        image = cv2.imread(str(path))
        if image is None:
            print("Could not read image: {}".format(path), file=sys.stderr)
            return 1
        image_sizes.append(image.shape[:2])
        del image

    total_input_pixels = sum(height * width for height, width in image_sizes)
    if args.max_input_megapix == -1:
        input_scale = 1.0
    else:
        input_budget = args.max_input_megapix * 1_000_000
        input_scale = min(1.0, (input_budget / total_input_pixels) ** 0.5)

    images = []
    for path in image_paths:
        image = read_scaled_image(cv2, path, input_scale)
        images.append(image)
        del image

    loaded_megapix = sum(
        image.shape[0] * image.shape[1] for image in images
    ) / 1_000_000
    print(
        "Stitching {} images at {:.1f} MP total; output cap: {} MP".format(
            len(images),
            loaded_megapix,
            "full resolution"
            if args.max_output_megapix == -1
            else "{:g}".format(args.max_output_megapix),
        )
    )

    print("Finding validated image overlaps...", flush=True)
    edges = estimate_transform_edges(
        cv2,
        np,
        images,
        args.registration_megapix,
        args.confidence,
        args.neighbor_window,
        args.transform_model,
    )
    transforms, component = maximum_spanning_tree(np, len(images), edges)
    if len(component) < 2:
        print(
            "Could not find a reliable overlapping image pair. "
            "Check that the images overlap and are in capture order.",
            file=sys.stderr,
        )
        return 1

    skipped = [
        path
        for index, path in enumerate(image_paths)
        if index not in transforms
    ]
    if skipped:
        print(
            (
                "Warning: {} image(s) had no reliable connection and will be "
                "omitted: {}"
            ).format(
                len(skipped),
                ", ".join(path.name for path in skipped),
            ),
            file=sys.stderr,
        )

    mosaic_images = [images[index] for index in component]
    mosaic_transforms = {
        mosaic_index: transforms[source_index]
        for mosaic_index, source_index in enumerate(component)
    }
    try:
        stitched = compose_mosaic(
            cv2,
            np,
            mosaic_images,
            mosaic_transforms,
            args.max_output_megapix,
            args.blend_mode,
        )
    except (cv2.error, ValueError) as error:
        print(
            "Could not compose affine mosaic: {}".format(error),
            file=sys.stderr,
        )
        return 1

    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), stitched):
        print(
            "Could not write stitched image: {}".format(output),
            file=sys.stderr,
        )
        return 1

    print(
        "Stitched {} of {} images using {} validated {} overlaps to {}".format(
            len(component),
            len(images),
            len(edges),
            args.transform_model,
            output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
