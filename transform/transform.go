package transform

import (
	"errors"
	"image"
	"image/color"
	"math"

	"github.com/ernyoke/imger/utils"
)

// Interpolation selects how RotateGray and RotateRGBA read pixels from the source image.
type Interpolation int

const (
	// InterNearest samples the source pixel containing the inverse-rotated coordinate. This is the
	// historical behaviour of RotateGray and RotateRGBA and the default when no interpolation is
	// given.
	InterNearest Interpolation = iota
	// InterLinear interpolates the source image bilinearly. Source coordinates follow the same
	// convention as InterNearest: integer coordinates address pixel positions (top-left pixel
	// corners), so a coordinate landing exactly on a pixel position returns that pixel unchanged
	// and quarter turns stay crisp. Samples outside the source image bounds count as black for
	// Gray and transparent black for RGBA, matching the zero value GrayAt/RGBAAt return for
	// points outside the bounds in the nearest-neighbour path.
	InterLinear
)

// RotateGray rotates a grayscale image counterclockwise with a given angle. The point which will represent the center
// ot the rotation is specified by the anchor argument. The result image can have its original size or it can be
// resized to fit in the area of the image.
// Example of usage:
//
//	res, err := transform.RotateGray(img, 90.0, image.Point{X: 512, Y: 512}, true)
//
// The anchor is expressed in the source image's own coordinate space, relative to img.Bounds().Min,
// and must fall inside [0, size] on both axes. The returned image is always indexed from (0, 0);
// pixels whose inverse-rotated position falls outside the source bounds are black.
//
// Pixels are sampled with nearest-neighbour interpolation by default, preserving the historical
// output. Passing InterLinear as the last argument enables bilinear interpolation for smoother
// diagonals on small textures. Only the last interpolation value is used; an unsupported value
// returns an error. For sources whose Bounds().Min is the origin, both modes produce the same
// sampling positions, so InterLinear is the only change in behaviour.
func RotateGray(img *image.Gray, angle float64, anchor image.Point, resizeToFit bool, interpolation ...Interpolation) (*image.Gray, error) {
	inter, err := resolveInterpolation(interpolation)
	if err != nil {
		return nil, err
	}
	if img == nil {
		return nil, errors.New("nil image")
	}
	bounds := img.Bounds()
	size := bounds.Size()
	if err := validateRotation(angle, anchor, size); err != nil {
		return nil, err
	}
	radians := angleToRadians(angle)
	newSize := size
	if resizeToFit {
		newSize = computeFitSize(size, radians)
	}
	offset := computeOffset(size, newSize)
	result := image.NewGray(image.Rect(0, 0, newSize.X, newSize.Y))
	if inter == InterLinear {
		utils.ParallelForEachPixel(newSize, func(x, y int) {
			sourceX, sourceY := getOriginalPixelPositionFloat(x, y, radians, anchor, offset, bounds.Min)
			result.SetGray(x, y, sampleGrayBilinear(img, bounds, sourceX, sourceY))
		})
		return result, nil
	}
	utils.ParallelForEachPixel(newSize, func(x, y int) {
		sourceX, sourceY := getOriginalPixelPosition(x, y, radians, anchor, offset)
		result.SetGray(x, y, img.GrayAt(sourceX+bounds.Min.X, sourceY+bounds.Min.Y))
	})
	return result, nil
}

// RotateRGBA rotates an RGBA image counterclockwise with a given angle. The point which will represent the center
// ot the rotation is specified by the anchor argument. The result image can have its original size or it can be
// resized to fit in the area of the image.
// Example of usage:
//
//	res, err := transform.RotateRGBA(img, 90.0, image.Point{X: 512, Y: 512}, true)
//
// The anchor and bounds semantics are identical to RotateGray.
//
// Pixels are sampled with nearest-neighbour interpolation by default. Passing InterLinear enables
// bilinear interpolation with premultiplied alpha: colour samples are weighted by their alpha, so
// semi-transparent edges blend without dark fringes and fully transparent samples contribute no
// colour. Alpha itself is interpolated linearly. Samples outside img.Bounds() are transparent
// black, and a sample whose interpolated alpha rounds to zero becomes transparent black. Only the
// last interpolation value is used; an unsupported value returns an error.
func RotateRGBA(img *image.RGBA, angle float64, anchor image.Point, resizeToFit bool, interpolation ...Interpolation) (*image.RGBA, error) {
	inter, err := resolveInterpolation(interpolation)
	if err != nil {
		return nil, err
	}
	if img == nil {
		return nil, errors.New("nil image")
	}
	bounds := img.Bounds()
	size := bounds.Size()
	if err := validateRotation(angle, anchor, size); err != nil {
		return nil, err
	}
	radians := angleToRadians(angle)
	newSize := size
	if resizeToFit {
		newSize = computeFitSize(size, radians)
	}
	offset := computeOffset(size, newSize)
	result := image.NewRGBA(image.Rect(0, 0, newSize.X, newSize.Y))
	if inter == InterLinear {
		utils.ParallelForEachPixel(newSize, func(x, y int) {
			sourceX, sourceY := getOriginalPixelPositionFloat(x, y, radians, anchor, offset, bounds.Min)
			result.SetRGBA(x, y, sampleRGBABilinear(img, bounds, sourceX, sourceY))
		})
		return result, nil
	}
	utils.ParallelForEachPixel(newSize, func(x, y int) {
		sourceX, sourceY := getOriginalPixelPosition(x, y, radians, anchor, offset)
		result.SetRGBA(x, y, img.RGBAAt(sourceX+bounds.Min.X, sourceY+bounds.Min.Y))
	})
	return result, nil
}

func resolveInterpolation(interpolation []Interpolation) (Interpolation, error) {
	if len(interpolation) == 0 {
		return InterNearest, nil
	}
	inter := interpolation[len(interpolation)-1]
	if inter != InterNearest && inter != InterLinear {
		return InterNearest, errors.New("unsupported interpolation")
	}
	return inter, nil
}

func validateRotation(angle float64, anchor image.Point, size image.Point) error {
	if math.IsNaN(angle) || math.IsInf(angle, 0) {
		return errors.New("invalid angle")
	}
	// The upper bound is inclusive to remain compatible with the historical validation, which
	// accepted an anchor on the far edge of the image.
	if anchor.X < 0 || anchor.Y < 0 || anchor.X > size.X || anchor.Y > size.Y {
		return errors.New("invalid anchor position")
	}
	return nil
}

func angleToRadians(angle float64) float64 {
	return angle * (math.Pi / 180)
}

func computeFitSize(size image.Point, radians float64) image.Point {
	a := math.Abs(float64(size.X) * math.Sin(radians))
	b := math.Abs(float64(size.X) * math.Cos(radians))
	c := math.Abs(float64(size.Y) * math.Sin(radians))
	d := math.Abs(float64(size.Y) * math.Cos(radians))
	return image.Point{X: int(c + b), Y: int(a + d)}
}

func computeOffset(size image.Point, fittingSize image.Point) image.Point {
	return image.Point{X: (fittingSize.X - size.X) / 2, Y: (fittingSize.Y - size.Y) / 2}
}

// getOriginalPixelPosition returns the source position of a destination pixel, relative to the
// source's Bounds().Min.
func getOriginalPixelPosition(x int, y int, radians float64, anchor image.Point, offset image.Point) (int, int) {
	originalX, originalY := getOriginalPixelPositionFloat(x, y, radians, anchor, offset, image.Point{})
	return int(math.Floor(originalX)), int(math.Floor(originalY))
}

// getOriginalPixelPositionFloat is the continuous counterpart of getOriginalPixelPosition. It
// uses the same inverse rotation and keeps the fractional part so that bilinear sampling can use
// it. The returned coordinates are relative to the source's Bounds().Min; min is only used to
// keep the destination grid aligned with the source grid.
func getOriginalPixelPositionFloat(x int, y int, radians float64, anchor image.Point, offset image.Point, min image.Point) (float64, float64) {
	dx := float64(x - anchor.X - offset.X)
	dy := float64(y - anchor.Y - offset.Y)
	originalX := math.Cos(radians)*dx - math.Sin(radians)*dy + float64(anchor.X)
	originalY := math.Sin(radians)*dx + math.Cos(radians)*dy + float64(anchor.Y)
	return originalX + float64(min.X), originalY + float64(min.Y)
}

// interpolationSnapEpsilon absorbs floating point noise in sin/cos (for example cos(90°) is about
// 6e-17) so that quarter turns map onto exact pixel positions instead of blending neighbours. It
// is far smaller than any meaningful sub-pixel offset.
const interpolationSnapEpsilon = 1e-9

func snapToInteger(value float64) float64 {
	rounded := math.Round(value)
	if math.Abs(value-rounded) <= interpolationSnapEpsilon {
		return rounded
	}
	return value
}

// bilinearSamplePoints returns the four source pixel positions surrounding the given absolute
// position and their bilinear weights. Flooring the coordinate selects the source pixel corner
// used by the nearest-neighbour path, so integer coordinates address the same pixel in both
// modes and quarter turns are not blurred.
func bilinearSamplePoints(x float64, y float64) ([4]image.Point, [4]float64) {
	x = snapToInteger(x)
	y = snapToInteger(y)
	x0 := math.Floor(x)
	y0 := math.Floor(y)
	fx := x - x0
	fy := y - y0
	ix := int(x0)
	iy := int(y0)
	points := [4]image.Point{
		{X: ix, Y: iy},
		{X: ix + 1, Y: iy},
		{X: ix, Y: iy + 1},
		{X: ix + 1, Y: iy + 1},
	}
	weights := [4]float64{
		(1 - fx) * (1 - fy),
		fx * (1 - fy),
		(1 - fx) * fy,
		fx * fy,
	}
	return points, weights
}

func sampleGrayBilinear(img *image.Gray, bounds image.Rectangle, x float64, y float64) color.Gray {
	points, weights := bilinearSamplePoints(x, y)
	var value float64
	for i, point := range points {
		weight := weights[i]
		if weight == 0 || !point.In(bounds) {
			// Points outside the source contribute black, like GrayAt outside the bounds.
			continue
		}
		value += weight * float64(img.GrayAt(point.X, point.Y).Y)
	}
	return color.Gray{Y: uint8(utils.ClampF64(math.Round(value), 0, 255))}
}

func sampleRGBABilinear(img *image.RGBA, bounds image.Rectangle, x float64, y float64) color.RGBA {
	points, weights := bilinearSamplePoints(x, y)
	var sumAlpha, sumRed, sumGreen, sumBlue float64
	for i, point := range points {
		weight := weights[i]
		if weight == 0 || !point.In(bounds) {
			// Points outside the source are transparent black, like RGBAAt outside the bounds.
			continue
		}
		pixel := img.RGBAAt(point.X, point.Y)
		// Weighting the colour by alpha (premultiplied interpolation) avoids dark fringes
		// around semi-transparent pixels: transparent samples add alpha but no colour.
		alpha := weight * float64(pixel.A)
		sumAlpha += alpha
		sumRed += alpha * float64(pixel.R)
		sumGreen += alpha * float64(pixel.G)
		sumBlue += alpha * float64(pixel.B)
	}
	roundedAlpha := math.Round(sumAlpha)
	if roundedAlpha == 0 {
		return color.RGBA{}
	}
	return color.RGBA{
		R: uint8(utils.ClampF64(math.Round(sumRed/sumAlpha), 0, 255)),
		G: uint8(utils.ClampF64(math.Round(sumGreen/sumAlpha), 0, 255)),
		B: uint8(utils.ClampF64(math.Round(sumBlue/sumAlpha), 0, 255)),
		A: uint8(utils.ClampF64(roundedAlpha, 0, 255)),
	}
}
