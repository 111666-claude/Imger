package blur

import (
	"image"
	"math"

	"github.com/ernyoke/imger/padding"
	"github.com/ernyoke/imger/utils"
)

// kernelSideLength returns the side length L of the square Gaussian kernel used for the given radius. It has to
// match the kernel built by the legacy 2D implementation: L = ceil(2*radius + 1).
func kernelSideLength(radius float64) int {
	return int(math.Ceil(2*radius + 1))
}

// generateGaussianKernel1D builds the normalized 1D Gaussian filter of the given side length.
//
// The unnormalized 2D Gaussian of the legacy implementation factors exactly into two identical 1D functions:
//
//	g(dx, dy) = C * exp(-(dx^2+dy^2)/(2*sigma^2))
//	          = (1/sqrt(2*pi*sigma^2) * exp(-dx^2/(2*sigma^2))) *
//	            (1/sqrt(2*pi*sigma^2) * exp(-dy^2/(2*sigma^2)))
//
// so normalizing each 1D vector independently yields the same weights as normalizing the full 2D kernel.
func generateGaussianKernel1D(length int, radius float64, sigma float64) []float64 {
	kernel := make([]float64, length)
	sigSqr := sigma * sigma
	normalizer := 1.0 / math.Sqrt(2*math.Pi*sigSqr)
	sum := 0.0
	for i := 0; i < length; i++ {
		distance := float64(i) - radius
		value := normalizer * math.Exp(-(distance*distance)/(2*sigSqr))
		kernel[i] = value
		sum += value
	}
	for i := range kernel {
		kernel[i] /= sum
	}
	// Floating point division leaves a sub-ULP normalization residual. Absorbing it into the center tap makes the
	// weights sum to exactly 1, which is a prerequisite for constant images to remain constant.
	center := int(math.Round(radius))
	residual := 0.0
	for i := range kernel {
		if i != center {
			residual += kernel[i]
		}
	}
	kernel[center] = 1.0 - residual
	return kernel
}

// kahanGrayRow convolves one row of a padded grayscale image (starting at rowStart in its Pix slice) with the
// 1D kernel using Kahan compensated summation. The compensation keeps the accumulated rounding error well below
// one uint8 level even for the long tap counts reached at large radii, which plain sequential summation does not
// guarantee.
func kahanGrayRow(pix []byte, rowStart int, kernel []float64) float64 {
	sum, compensation := 0.0, 0.0
	for k, weight := range kernel {
		term := float64(pix[rowStart+k])*weight - compensation
		updated := sum + term
		compensation = (updated - sum) - term
		sum = updated
	}
	return sum
}

// kahanRGBARow convolves one row of a padded RGBA image (starting at rowStart in its Pix slice) with the 1D kernel
// for the R, G and B channels separately using Kahan compensated summation.
func kahanRGBARow(pix []byte, rowStart int, kernel []float64) (float64, float64, float64) {
	sumR, sumG, sumB := 0.0, 0.0, 0.0
	compR, compG, compB := 0.0, 0.0, 0.0
	index := rowStart
	for _, weight := range kernel {
		termR := float64(pix[index])*weight - compR
		updatedR := sumR + termR
		compR = (updatedR - sumR) - termR
		sumR = updatedR

		termG := float64(pix[index+1])*weight - compG
		updatedG := sumG + termG
		compG = (updatedG - sumG) - termG
		sumG = updatedG

		termB := float64(pix[index+2])*weight - compB
		updatedB := sumB + termB
		compB = (updatedB - sumB) - termB
		sumB = updatedB

		index += 4
	}
	return sumR, sumG, sumB
}

// kahanColumn convolves one column of the float64 intermediate buffer. Consecutive rows are rowStride values apart
// and the column starts at columnStart.
func kahanColumn(buffer []float64, columnStart int, rowStride int, kernel []float64) float64 {
	sum, compensation := 0.0, 0.0
	index := columnStart
	for _, weight := range kernel {
		term := buffer[index]*weight - compensation
		updated := sum + term
		compensation = (updated - sum) - term
		sum = updated
		index += rowStride
	}
	return sum
}

// toUint8Pixel clamps a float64 pixel value to the uint8 range and rounds to the nearest integer. Plain truncation
// would turn a mathematically exact constant output such as 127.99999999999997 into 126; the accumulated float64
// error of the two passes is far smaller than 0.5, so round-to-nearest preserves constant images exactly while
// staying within one uint8 level of the legacy truncating output on arbitrary inputs.
func toUint8Pixel(value float64) uint8 {
	value = utils.ClampF64(value, utils.MinUint8, float64(utils.MaxUint8))
	return uint8(math.Round(value))
}

// toZeroOriginGray returns a copy of img whose bounds start at (0, 0). The shared padding implementation indexes
// writes relative to a zero-origin backing array, so feeding it an image with non-zero bounds minima would silently
// drop pixels; normalizing the origin here keeps GaussianBlurGray correct for arbitrary bounds.
func toZeroOriginGray(img *image.Gray) *image.Gray {
	if img.Bounds().Min.Eq(image.Point{}) {
		return img
	}
	shifted := image.NewGray(image.Rect(0, 0, img.Bounds().Dx(), img.Bounds().Dy()))
	for y := 0; y < img.Bounds().Dy(); y++ {
		for x := 0; x < img.Bounds().Dx(); x++ {
			shifted.SetGray(x, y, img.GrayAt(x+img.Bounds().Min.X, y+img.Bounds().Min.Y))
		}
	}
	return shifted
}

// toZeroOriginRGBA is the RGBA counterpart of toZeroOriginGray.
func toZeroOriginRGBA(img *image.RGBA) *image.RGBA {
	if img.Bounds().Min.Eq(image.Point{}) {
		return img
	}
	shifted := image.NewRGBA(image.Rect(0, 0, img.Bounds().Dx(), img.Bounds().Dy()))
	for y := 0; y < img.Bounds().Dy(); y++ {
		for x := 0; x < img.Bounds().Dx(); x++ {
			shifted.Set(x, y, img.RGBAAt(x+img.Bounds().Min.X, y+img.Bounds().Min.Y))
		}
	}
	return shifted
}

// gaussianBlurGraySeparable applies the Gaussian blur to a grayscale image as two 1D convolutions.
//
// The image is padded exactly once with the same Paddings the legacy 2D convolution used (anchor ceil(radius) on a
// kernel of side L), so every border mode behaves identically. The horizontal pass writes float64 results into a
// full-size intermediate buffer; the vertical pass reads that buffer and only the final pixel values are clamped
// and rounded, so no intermediate precision is lost to premature truncation.
func gaussianBlurGraySeparable(img *image.Gray, radius float64, sigma float64, border padding.Border) (*image.Gray, error) {
	length := kernelSideLength(radius)
	anchor := image.Point{X: int(math.Ceil(radius)), Y: int(math.Ceil(radius))}
	kernel := generateGaussianKernel1D(length, radius, sigma)

	origin := img.Bounds().Min
	img = toZeroOriginGray(img)
	padded, err := padding.PaddingGray(img, image.Point{X: length, Y: length}, anchor, border)
	if err != nil {
		return nil, err
	}

	originalSize := img.Bounds().Size()
	paddedSize := padded.Bounds().Size()
	paddedStride := padded.Stride

	// Intermediate result of the horizontal pass. It keeps the padded height because the vertical pass still needs
	// the border rows; its width equals the original image width.
	intermediate := make([]float64, originalSize.X*paddedSize.Y)

	utils.ParallelForEachPixel(image.Point{X: originalSize.X, Y: paddedSize.Y}, func(x int, y int) {
		intermediate[y*originalSize.X+x] = kahanGrayRow(padded.Pix, y*paddedStride+x, kernel)
	})

	resultImage := image.NewGray(img.Bounds().Add(origin))
	resultStride := resultImage.Stride
	utils.ParallelForEachPixel(originalSize, func(x int, y int) {
		// Row y of the original image starts at padded row anchor.Y; see PaddingGray.
		sum := kahanColumn(intermediate, y*originalSize.X+x, originalSize.X, kernel)
		// The backing slice of an image created with non-zero bounds still covers relative coordinates, so direct
		// Pix indexing (unlike image.Image.Set) writes the pixel correctly for arbitrary bounds minima.
		resultImage.Pix[y*resultStride+x] = toUint8Pixel(sum)
	})
	return resultImage, nil
}

// gaussianBlurRGBASeparable applies the separable Gaussian blur to an RGBA image. Only the R, G and B channels are
// filtered, using one shared float64 intermediate buffer; the alpha channel is copied from the input unchanged,
// matching the legacy ConvolveRGBA behavior.
func gaussianBlurRGBASeparable(img *image.RGBA, radius float64, sigma float64, border padding.Border) (*image.RGBA, error) {
	length := kernelSideLength(radius)
	anchor := image.Point{X: int(math.Ceil(radius)), Y: int(math.Ceil(radius))}
	kernel := generateGaussianKernel1D(length, radius, sigma)

	origin := img.Bounds().Min
	img = toZeroOriginRGBA(img)
	padded, err := padding.PaddingRGBA(img, image.Point{X: length, Y: length}, anchor, border)
	if err != nil {
		return nil, err
	}

	originalSize := img.Bounds().Size()
	paddedSize := padded.Bounds().Size()
	paddedStride := padded.Stride
	imgStride := img.Stride

	// Three consecutive float64 values (R, G, B) per intermediate pixel.
	intermediate := make([]float64, originalSize.X*paddedSize.Y*3)

	utils.ParallelForEachPixel(image.Point{X: originalSize.X, Y: paddedSize.Y}, func(x int, y int) {
		sumR, sumG, sumB := kahanRGBARow(padded.Pix, y*paddedStride+x*4, kernel)
		offset := (y*originalSize.X + x) * 3
		intermediate[offset] = sumR
		intermediate[offset+1] = sumG
		intermediate[offset+2] = sumB
	})

	resultImage := image.NewRGBA(img.Bounds().Add(origin))
	resultStride := resultImage.Stride
	utils.ParallelForEachPixel(originalSize, func(x int, y int) {
		columnStart := (y*originalSize.X + x) * 3
		sumR := kahanColumn(intermediate, columnStart, originalSize.X*3, kernel)
		sumG := kahanColumn(intermediate, columnStart+1, originalSize.X*3, kernel)
		sumB := kahanColumn(intermediate, columnStart+2, originalSize.X*3, kernel)
		// The backing slice of an image created with non-zero bounds still covers relative coordinates, so direct
		// Pix indexing (unlike image.Image.Set) writes the pixel correctly for arbitrary bounds minima. Alpha is
		// preserved from the input.
		offset := y*resultStride + x*4
		resultImage.Pix[offset] = toUint8Pixel(sumR)
		resultImage.Pix[offset+1] = toUint8Pixel(sumG)
		resultImage.Pix[offset+2] = toUint8Pixel(sumB)
		resultImage.Pix[offset+3] = img.Pix[y*imgStride+x*4+3]
	})
	return resultImage, nil
}
