package blur

import (
	"errors"
	"image"
	"math"

	"github.com/ernyoke/imger/convolution"
	"github.com/ernyoke/imger/padding"
)

// BoxGray applies average blur to a grayscale image. The amount of bluring effect depends on the kernel size, where
// both width and height can be specified. The anchor point specifies a point inside the kernel. The pixel value
// will be updated after the convolution was done for the given area.
// Border types supported: see convolution package.
func BoxGray(img *image.Gray, kernelSize image.Point, anchor image.Point, border padding.Border) (*image.Gray, error) {
	kernel := generateBoxKernel(&kernelSize)
	return convolution.ConvolveGray(img, kernel.Normalize(), anchor, border)
}

// BoxRGBA applies average blur to an RGBA image. The amount of bluring effect depends on the kernel size, where
// both width and height can be specified. The anchor point specifies a point inside the kernel. The pixel value
// will be updated after the convolution was done for the given area.
// Border types supported: see convolution package.
func BoxRGBA(img *image.RGBA, kernelSize image.Point, anchor image.Point, border padding.Border) (*image.RGBA, error) {
	kernel := generateBoxKernel(&kernelSize)
	return convolution.ConvolveRGBA(img, kernel.Normalize(), anchor, border)
}

// GaussianBlurGray applies Gaussian blur to a grayscale image. The amount of bluring effect depends on the kernel
// radius and sigma value. For border types see convolution package.
//
// The Gaussian kernel is separable, so the blur is evaluated as two successive 1D convolutions (horizontal then
// vertical) instead of one 2D convolution. With a kernel side length of L the cost drops from L^2 to 2*L
// multiply-accumulate operations per pixel while producing the same result (up to floating point rounding) as the
// former 2D implementation under the same radius, sigma and border mode. The intermediate image is stored at full
// float64 precision; values are clamped and converted to uint8 only in the final step.
func GaussianBlurGray(img *image.Gray, radius float64, sigma float64, border padding.Border) (*image.Gray, error) {
	if err := validateGaussianParams(radius, sigma); err != nil {
		return nil, err
	}
	return gaussianBlurGraySeparable(img, radius, sigma, border)
}

// GaussianBlurRGBA applies Gaussian blur to an RGBA image. The amount of bluring effect depends on the kernel radius
// and sigma value. For border types see convolution package.
//
// As GaussianBlurGray, the filter is applied as two separable 1D passes. Only the R, G, B channels are filtered;
// the alpha channel and the image bounds are preserved unchanged.
func GaussianBlurRGBA(img *image.RGBA, radius float64, sigma float64, border padding.Border) (*image.RGBA, error) {
	if err := validateGaussianParams(radius, sigma); err != nil {
		return nil, err
	}
	return gaussianBlurRGBASeparable(img, radius, sigma, border)
}

// validateGaussianParams rejects every parameter combination that would not define a finite positive Gaussian.
func validateGaussianParams(radius, sigma float64) error {
	if math.IsNaN(radius) || math.IsInf(radius, 0) || radius <= 0 {
		return errors.New("radius must be bigger then 0")
	}
	if math.IsNaN(sigma) || math.IsInf(sigma, 0) || sigma <= 0 {
		return errors.New("sigma must be bigger then 0")
	}
	return nil
}

// -------------------------------------------------------------------------------------------------------
func generateBoxKernel(kernelSize *image.Point) *convolution.Kernel {
	kernel, _ := convolution.NewKernel(kernelSize.X, kernelSize.Y)
	for x := 0; x < kernelSize.X; x++ {
		for y := 0; y < kernelSize.Y; y++ {
			kernel.Set(x, y, 1.0/float64(kernelSize.X*kernelSize.Y))
		}
	}
	return kernel
}
