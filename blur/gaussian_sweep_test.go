package blur

import (
	"testing"

	"github.com/ernyoke/imger/padding"
)

// TestGaussianBlurRadiusSweep broadens the legacy comparison to many integer and fractional radii on both types.
func TestGaussianBlurRadiusSweep(t *testing.T) {
	gray := randomGrayImage(48, 33, 555)
	rgba := randomRGBAImage(48, 33, 777)
	borders := []padding.Border{padding.BorderConstant, padding.BorderReplicate, padding.BorderReflect}
	for r := 1.0; r <= 12; r += 1.5 {
		for _, b := range borders {
			lg, _ := legacyGaussianBlurGray(gray, r, r/2+0.5, b)
			ng, err := GaussianBlurGray(gray, r, r/2+0.5, b)
			if err != nil {
				t.Fatal(err)
			}
			if d, at := maxGrayDelta(lg, ng); d > 1 {
				t.Fatalf("gray r=%v border=%v delta=%d at %v", r, b, d, at)
			}
			lr, _ := legacyGaussianBlurRGBA(rgba, r, r/2+0.5, b)
			nr, err := GaussianBlurRGBA(rgba, r, r/2+0.5, b)
			if err != nil {
				t.Fatal(err)
			}
			if d, at := maxRGBADelta(lr, nr); d > 1 {
				t.Fatalf("rgba r=%v border=%v delta=%d at %v", r, b, d, at)
			}
		}
	}
}
