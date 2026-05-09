package io

import (
	"fmt"
	"image"
	_ "image/jpeg"
	"image/png"
	"os"

	"sketch/internal/imgx"
)

func LoadImage(path string) (image.Image, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("opening input file: %w", err)
	}
	defer file.Close()

	img, format, err := image.Decode(file)
	if err != nil {
		return nil, fmt.Errorf("decoding image (format %s): %w", format, err)
	}
	return img, nil
}

// AlphaMask16 returns a Gray16 mask where 65535 = fully opaque and 0 = fully
// transparent. Returns nil if the image has no transparency at all (every
// pixel fully opaque) so callers can skip masking work.
func AlphaMask16(img image.Image) *image.Gray16 {
	bounds := img.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	dst := image.NewGray16(image.Rect(0, 0, w, h))
	minX := bounds.Min.X
	minY := bounds.Min.Y
	hasTransparent := false
	for y := 0; y < h; y++ {
		rowBase := y * dst.Stride
		for x := 0; x < w; x++ {
			_, _, _, a := img.At(minX+x, minY+y).RGBA()
			if a < 0xFFFF {
				hasTransparent = true
			}
			imgx.Set16(dst.Pix, rowBase+x*2, uint16(a))
		}
	}
	if !hasTransparent {
		return nil
	}
	return dst
}

func SaveImage(path string, img image.Image) error {
	file, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("creating output file: %w", err)
	}
	defer file.Close()

	err = png.Encode(file, img)
	if err != nil {
		return fmt.Errorf("encoding PNG: %w", err)
	}
	return nil
}
