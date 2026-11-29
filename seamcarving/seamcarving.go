// Package seamcarving implements content aware image resizing (seam carving).
//
// Instead of scaling every pixel of the image, seam carving removes connected chains of
// pixels, called seams, which contain the least visual information. The information of a
// pixel is estimated from the local luminance gradient: a pixel on a strong edge (for
// example the outline of a character) has a high energy, while a flat sky or a blurred
// background has a low energy. Removing low energy seams therefore narrows or shortens an
// image without squeezing the subjects inside it the way plain scaling does.
//
// The package supports shrinking both dimensions. The count based API (CarveWidth,
// CarveHeight and their Gray counterparts) removes a given number of seams. The scale
// factor API (CarveWidthScaleRGBA, CarveHeightScaleRGBA, CarveWidthScaleGray,
// CarveHeightScaleGray, CarveRGBA, CarveGray) derives the seam count from a factor between
// 0 and 1. A protection mask (image.Alpha, see NewMask and SetProtected) keeps a selected
// subject from being removed.
package seamcarving

import (
	"errors"
	"image"
	"image/color"
)

// ErrInvalidSize is returned when the requested number of seams is negative or would leave
// the image with no pixels along the carved axis.
var ErrInvalidSize = errors.New("seam carving: invalid target size")

// ErrMaskSizeMismatch is returned when the protection mask does not have the same width
// and height as the image being carved.
var ErrMaskSizeMismatch = errors.New("seam carving: protection mask size does not match image size")

// ErrMaskBoundsMismatch is returned when the protection mask has the size of the image but
// a different origin.
var ErrMaskBoundsMismatch = errors.New("seam carving: protection mask bounds do not match image bounds")

// ErrCannotEnlarge is returned when a scale factor is not strictly between 0 and 1. Seam
// carving in this package only removes seams; it never inserts them, so enlargement is not
// supported.
var ErrCannotEnlarge = errors.New("seam carving: only shrinking is supported, use a scale factor between 0 and 1")

// ErrNilImage is returned when a nil image is passed in.
var ErrNilImage = errors.New("seam carving: image is nil")

// Mask is an alias for image.Alpha used as protection mask. A mask pixel with a non zero
// alpha value protects the corresponding image pixel; a fully transparent pixel, or a nil
// mask, leaves the image pixel unprotected.
type Mask = image.Alpha

// NewMask returns a transparent protection mask matching the given image bounds. The caller
// can then mark protected pixels with SetProtected.
func NewMask(bounds image.Rectangle) *Mask {
	return image.NewAlpha(bounds)
}

// SetProtected marks or unmarks the pixel at (x, y) of the mask as protected. The coordinates
// are absolute and follow the mask bounds origin. Coordinates outside the mask are ignored.
func SetProtected(mask *Mask, x int, y int, protected bool) {
	if mask == nil || !image.Pt(x, y).In(mask.Bounds()) {
		return
	}
	var a uint8
	if protected {
		a = 0xff
	}
	mask.SetAlpha(x, y, color.Alpha{A: a})
}

// CarveWidth removes count vertical seams from the RGBA image, reducing its width by count
// while keeping its height. A vertical seam is a connected path from the top row to the
// bottom row which moves by at most one column per row. Every iteration selects the seam with
// the smallest cumulative luminance gradient energy, removes it, recomputes the energy of the
// pixels whose neighbourhood changed, then repeats.
//
// A count of 0 returns an unchanged copy. A negative count, or a count that would leave the
// image with no columns (count >= width), returns ErrInvalidSize. The result is a new image
// with bounds image.Rect(0, 0, width-count, height); the input image is never modified and
// the input origin is honoured only while reading.
//
// The protection mask (which may be nil) must have exactly the same bounds as the image,
// otherwise ErrMaskBoundsMismatch or ErrMaskSizeMismatch is returned. Protected pixels receive
// a prohibitive energy penalty, so a seam through unprotected pixels is always preferred when
// one exists. If every pixel of a row is protected the seam still passes through it, selecting
// the lowest energy protected pixel.
//
// Selection is deterministic. The cumulative cost is computed with integer arithmetic, ties
// prefer the predecessor in the order "straight up", "upper left", "upper right", and the
// bottom endpoint tie prefers the leftmost column. The same input therefore always produces
// bit identical output.
//
// Fully transparent RGBA pixels contribute no luminance (their colour is treated as
// premultiplied by alpha), so they have the lowest possible energy and are removed first.
// Alpha values themselves are copied verbatim when a seam is removed; no blending is applied.
func CarveWidth(img *image.RGBA, count int, mask *Mask) (*image.RGBA, error) {
	if img == nil {
		return nil, ErrNilImage
	}
	size := img.Bounds().Size()
	if err := validateCount(count, size.X); err != nil {
		return nil, err
	}
	if err := validateMask(img.Bounds(), mask); err != nil {
		return nil, err
	}
	if count == 0 {
		return copyRGBA(img), nil
	}
	c := buildRGBA(img, mask)
	c.carveVertical(count)
	return c.toRGBA(), nil
}

// CarveHeight removes count horizontal seams from the RGBA image, reducing its height by
// count while keeping its width. A horizontal seam is a connected path from the left column
// to the right column which moves by at most one row per column. All other rules, error
// conditions and determinism guarantees match CarveWidth. The result has bounds
// image.Rect(0, 0, width, height-count).
func CarveHeight(img *image.RGBA, count int, mask *Mask) (*image.RGBA, error) {
	if img == nil {
		return nil, ErrNilImage
	}
	size := img.Bounds().Size()
	if err := validateCount(count, size.Y); err != nil {
		return nil, err
	}
	if err := validateMask(img.Bounds(), mask); err != nil {
		return nil, err
	}
	if count == 0 {
		return copyRGBA(img), nil
	}
	c := buildRGBA(img, mask)
	c.carveHorizontal(count)
	return c.toRGBA(), nil
}

// CarveWidthGray is the image.Gray counterpart of CarveWidth.
func CarveWidthGray(img *image.Gray, count int, mask *Mask) (*image.Gray, error) {
	if img == nil {
		return nil, ErrNilImage
	}
	size := img.Bounds().Size()
	if err := validateCount(count, size.X); err != nil {
		return nil, err
	}
	if err := validateMask(img.Bounds(), mask); err != nil {
		return nil, err
	}
	if count == 0 {
		return copyGray(img), nil
	}
	c := buildGray(img, mask)
	c.carveVertical(count)
	return c.toGray(), nil
}

// CarveHeightGray is the image.Gray counterpart of CarveHeight.
func CarveHeightGray(img *image.Gray, count int, mask *Mask) (*image.Gray, error) {
	if img == nil {
		return nil, ErrNilImage
	}
	size := img.Bounds().Size()
	if err := validateCount(count, size.Y); err != nil {
		return nil, err
	}
	if err := validateMask(img.Bounds(), mask); err != nil {
		return nil, err
	}
	if count == 0 {
		return copyGray(img), nil
	}
	c := buildGray(img, mask)
	c.carveHorizontal(count)
	return c.toGray(), nil
}

// CarveWidthScaleRGBA removes vertical seams so that the width becomes int(width * fx).
// The factor fx must be strictly between 0 and 1, otherwise ErrCannotEnlarge is returned.
// The height is unchanged. All other rules match CarveWidth.
func CarveWidthScaleRGBA(img *image.RGBA, fx float64, mask *Mask) (*image.RGBA, error) {
	if img == nil {
		return nil, ErrNilImage
	}
	target, err := scaledTarget(img.Bounds().Size().X, fx)
	if err != nil {
		return nil, err
	}
	return CarveWidth(img, img.Bounds().Size().X-target, mask)
}

// CarveHeightScaleRGBA removes horizontal seams so that the height becomes int(height * fy).
// The factor fy must be strictly between 0 and 1. See CarveWidthScaleRGBA for the other rules.
func CarveHeightScaleRGBA(img *image.RGBA, fy float64, mask *Mask) (*image.RGBA, error) {
	if img == nil {
		return nil, ErrNilImage
	}
	target, err := scaledTarget(img.Bounds().Size().Y, fy)
	if err != nil {
		return nil, err
	}
	return CarveHeight(img, img.Bounds().Size().Y-target, mask)
}

// CarveWidthScaleGray is the image.Gray counterpart of CarveWidthScaleRGBA.
func CarveWidthScaleGray(img *image.Gray, fx float64, mask *Mask) (*image.Gray, error) {
	if img == nil {
		return nil, ErrNilImage
	}
	target, err := scaledTarget(img.Bounds().Size().X, fx)
	if err != nil {
		return nil, err
	}
	return CarveWidthGray(img, img.Bounds().Size().X-target, mask)
}

// CarveHeightScaleGray is the image.Gray counterpart of CarveHeightScaleRGBA.
func CarveHeightScaleGray(img *image.Gray, fy float64, mask *Mask) (*image.Gray, error) {
	if img == nil {
		return nil, ErrNilImage
	}
	target, err := scaledTarget(img.Bounds().Size().Y, fy)
	if err != nil {
		return nil, err
	}
	return CarveHeightGray(img, img.Bounds().Size().Y-target, mask)
}

// CarveRGBA first narrows the RGBA image to int(width * fx) with CarveWidth, then shortens the
// result to int(height * fy) with CarveHeight. Both factors must be strictly between 0 and 1.
// The protection mask applies to the original image; it is tracked along both stages so the
// protected subject stays protected after the first (width) stage as well.
func CarveRGBA(img *image.RGBA, fx float64, fy float64, mask *Mask) (*image.RGBA, error) {
	if img == nil {
		return nil, ErrNilImage
	}
	width, err := scaledTarget(img.Bounds().Size().X, fx)
	if err != nil {
		return nil, err
	}
	height, err := scaledTarget(img.Bounds().Size().Y, fy)
	if err != nil {
		return nil, err
	}
	if err := validateMask(img.Bounds(), mask); err != nil {
		return nil, err
	}
	c := buildRGBA(img, mask)
	c.carveVertical(img.Bounds().Size().X - width)
	c.carveHorizontal(img.Bounds().Size().Y - height)
	return c.toRGBA(), nil
}

// CarveGray is the image.Gray counterpart of CarveRGBA.
func CarveGray(img *image.Gray, fx float64, fy float64, mask *Mask) (*image.Gray, error) {
	if img == nil {
		return nil, ErrNilImage
	}
	width, err := scaledTarget(img.Bounds().Size().X, fx)
	if err != nil {
		return nil, err
	}
	height, err := scaledTarget(img.Bounds().Size().Y, fy)
	if err != nil {
		return nil, err
	}
	if err := validateMask(img.Bounds(), mask); err != nil {
		return nil, err
	}
	c := buildGray(img, mask)
	c.carveVertical(img.Bounds().Size().X - width)
	c.carveHorizontal(img.Bounds().Size().Y - height)
	return c.toGray(), nil
}

func validateCount(count, size int) error {
	if count < 0 || count >= size {
		return ErrInvalidSize
	}
	return nil
}

func scaledTarget(size int, factor float64) (int, error) {
	if !(factor > 0 && factor < 1) {
		return 0, ErrCannotEnlarge
	}
	target := int(float64(size) * factor)
	if target < 1 {
		target = 1
	}
	if target >= size {
		return 0, ErrCannotEnlarge
	}
	return target, nil
}

func validateMask(bounds image.Rectangle, mask *Mask) error {
	if mask == nil {
		return nil
	}
	if mask.Bounds().Eq(bounds) {
		return nil
	}
	if mask.Bounds().Size().Eq(bounds.Size()) {
		return ErrMaskBoundsMismatch
	}
	return ErrMaskSizeMismatch
}

// copyRGBA returns an independent copy with the same bounds, used for a count of zero so the
// caller can never accidentally share memory with (and mutate) the input.
func copyRGBA(img *image.RGBA) *image.RGBA {
	bounds := img.Bounds()
	res := image.NewRGBA(bounds)
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			res.SetRGBA(x, y, img.RGBAAt(x, y))
		}
	}
	return res
}

// copyGray returns an independent copy with the same bounds for a count of zero.
func copyGray(img *image.Gray) *image.Gray {
	bounds := img.Bounds()
	res := image.NewGray(bounds)
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			res.SetGray(x, y, img.GrayAt(x, y))
		}
	}
	return res
}
