package blur

import (
	"fmt"
	"testing"

	"github.com/ernyoke/imger/padding"
)

// Benchmarks compare the legacy full-2D convolution against the separable two-pass implementation at two radii.
//
// Reproducible run (timing is machine dependent, the comparison is not):
//
//	go test ./blur/ -run=^$ -bench='Gaussian' -benchtime=200x -count=3
//
// Per-pixel arithmetic, kernel side length L = ceil(2*radius+1):
//
//	legacy 2D : L*L multiply-accumulate operations per pixel per channel
//	separable : 2*L multiply-accumulate operations per pixel per channel (L horizontal + L vertical)
//
// so the work ratio is L/2 and grows linearly with the radius. The measured numbers below additionally include
// padding allocation and (for the legacy path) the construction of the 2D kernel.
var benchmarkRadii = []float64{5, 15}

const (
	benchmarkWidth  = 256
	benchmarkHeight = 256
)

func BenchmarkGaussianBlurGray(b *testing.B) {
	img := randomGrayImage(benchmarkWidth, benchmarkHeight, 2026)
	for _, radius := range benchmarkRadii {
		length := kernelSideLength(radius)
		b.Run(fmt.Sprintf("legacy2D/r%02d_L%d", int(radius), length), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if _, err := legacyGaussianBlurGray(img, radius, radius, padding.BorderReflect); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(fmt.Sprintf("separable/r%02d_L%d", int(radius), length), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if _, err := GaussianBlurGray(img, radius, radius, padding.BorderReflect); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkGaussianBlurRGBA(b *testing.B) {
	img := randomRGBAImage(benchmarkWidth, benchmarkHeight, 2026)
	for _, radius := range benchmarkRadii {
		length := kernelSideLength(radius)
		b.Run(fmt.Sprintf("legacy2D/r%02d_L%d", int(radius), length), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if _, err := legacyGaussianBlurRGBA(img, radius, radius, padding.BorderReflect); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(fmt.Sprintf("separable/r%02d_L%d", int(radius), length), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if _, err := GaussianBlurRGBA(img, radius, radius, padding.BorderReflect); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
