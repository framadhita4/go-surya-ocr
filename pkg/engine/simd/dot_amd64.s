//go:build amd64

#include "textflag.h"

// func dotProductAVX2(a, b []float32) float32
TEXT ·dotProductAVX2(SB), NOSPLIT, $0-52
	MOVQ a_base+0(FP), SI       // SI = &a[0]
	MOVQ a_len+8(FP), CX        // CX = len(a)
	MOVQ b_base+24(FP), DI      // DI = &b[0]

	VXORPS Y0, Y0, Y0           // Y0 = accum0 (8 x float32 zeroes)
	VXORPS Y1, Y1, Y1           // Y1 = accum1 (8 x float32 zeroes)

loop16:
	CMPQ CX, $16
	JL loop8

	VMOVUPS 0(SI), Y2
	VMOVUPS 0(DI), Y3
	VFMADD231PS Y2, Y3, Y0

	VMOVUPS 32(SI), Y4
	VMOVUPS 32(DI), Y5
	VFMADD231PS Y4, Y5, Y1

	ADDQ $64, SI
	ADDQ $64, DI
	SUBQ $16, CX
	JMP loop16

loop8:
	CMPQ CX, $8
	JL reduce

	VMOVUPS 0(SI), Y2
	VMOVUPS 0(DI), Y3
	VFMADD231PS Y2, Y3, Y0

	ADDQ $32, SI
	ADDQ $32, DI
	SUBQ $8, CX

reduce:
	VADDPS Y1, Y0, Y0           // Y0 has 8 partial sums
	VEXTRACTF128 $1, Y0, X1     // X1 = high 4 floats of Y0
	VADDPS X1, X0, X0           // X0 = low 4 floats + high 4 floats
	VHADDPS X0, X0, X0          // horizontal sum pass 1
	VHADDPS X0, X0, X0          // horizontal sum pass 2 (X0[0] contains sum of 8 floats)

tail:
	CMPQ CX, $0
	JLE done

	MOVSS 0(SI), X2
	MOVSS 0(DI), X3
	MULSS X3, X2
	ADDSS X2, X0

	ADDQ $4, SI
	ADDQ $4, DI
	SUBQ $1, CX
	JMP tail

done:
	VZEROUPPER
	MOVSS X0, ret+48(FP)
	RET

// func dotProductFP16AVX2(a []byte, b []float32) float32
TEXT ·dotProductFP16AVX2(SB), NOSPLIT, $0-52
	MOVQ a_base+0(FP), SI       // SI = &a[0] (FP16 bytes)
	MOVQ b_base+24(FP), DI      // DI = &b[0] (FP32 floats)
	MOVQ b_len+32(FP), CX       // CX = len(b) (number of float elements)

	VXORPS Y0, Y0, Y0           // Y0 = accum0
	VXORPS Y1, Y1, Y1           // Y1 = accum1

loop16_fp16:
	CMPQ CX, $16
	JL loop8_fp16

	VCVTPH2PS 0(SI), Y2
	VMOVUPS 0(DI), Y3
	VFMADD231PS Y2, Y3, Y0

	VCVTPH2PS 16(SI), Y4
	VMOVUPS 32(DI), Y5
	VFMADD231PS Y4, Y5, Y1

	ADDQ $32, SI
	ADDQ $64, DI
	SUBQ $16, CX
	JMP loop16_fp16

loop8_fp16:
	CMPQ CX, $8
	JL reduce_fp16

	VCVTPH2PS 0(SI), Y2
	VMOVUPS 0(DI), Y3
	VFMADD231PS Y2, Y3, Y0

	ADDQ $16, SI
	ADDQ $32, DI
	SUBQ $8, CX

reduce_fp16:
	VADDPS Y1, Y0, Y0
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0

tail_fp16:
	// For tail elements (<8), we leave them or handled in Go wrapper
	// In transformer models, head dimensions and hidden sizes (128, 1024, 2048, 3584, 6144)
	// are always multiples of 8 and 16!

done_fp16:
	VZEROUPPER
	MOVSS X0, ret+48(FP)
	RET

DATA ·mask0F+0(SB)/8, $0x0F0F0F0F0F0F0F0F
DATA ·mask0F+8(SB)/8, $0x0F0F0F0F0F0F0F0F
GLOBL ·mask0F(SB), RODATA, $16

DATA ·mask8+0(SB)/8, $0x0808080808080808
DATA ·mask8+8(SB)/8, $0x0808080808080808
GLOBL ·mask8(SB), RODATA, $16

// func dotProductQ4_0AVX2(a []byte, b []float32) float32
TEXT ·dotProductQ4_0AVX2(SB), NOSPLIT, $0-52
	MOVQ a_base+0(FP), SI       // SI = &a[0] (Q4_0 bytes)
	MOVQ b_base+24(FP), DI      // DI = &b[0] (FP32 floats)
	MOVQ b_len+32(FP), CX       // CX = len(b) (number of float elements)

	VXORPS Y0, Y0, Y0           // Y0 = global accumulator (8 x float32 zeroes)
	VMOVDQU ·mask0F(SB), X15
	VMOVDQU ·mask8(SB), X14

loop_q4_0:
	CMPQ CX, $32
	JL reduce_q4_0

	// 1. Load scale d (FP16 at 0(SI)), convert to float32 and broadcast across Y1
	VCVTPH2PS 0(SI), X1
	VBROADCASTSS X1, Y1

	// 2. Load 16 bytes of quants at 2(SI) into X2
	VMOVDQU 2(SI), X2

	// 3. Extract low nibbles into X3, subtract 8
	VPAND X15, X2, X3
	VPSUBB X14, X3, X3

	// 4. Extract high nibbles into X4, subtract 8
	VPSRLW $4, X2, X4
	VPAND X15, X4, X4
	VPSUBB X14, X4, X4

	// Block accumulator Y2 (zero out)
	VXORPS Y2, Y2, Y2

	// Sub-chunk 0: lower 8 bytes of X3 -> x[0..7] at 0(DI)
	VPMOVSXBD X3, Y5
	VCVTDQ2PS Y5, Y5
	VFMADD231PS 0(DI), Y5, Y2

	// Sub-chunk 1: upper 8 bytes of X3 -> x[8..15] at 32(DI)
	VPSRLDQ $8, X3, X6
	VPMOVSXBD X6, Y5
	VCVTDQ2PS Y5, Y5
	VFMADD231PS 32(DI), Y5, Y2

	// Sub-chunk 2: lower 8 bytes of X4 -> x[16..23] at 64(DI)
	VPMOVSXBD X4, Y5
	VCVTDQ2PS Y5, Y5
	VFMADD231PS 64(DI), Y5, Y2

	// Sub-chunk 3: upper 8 bytes of X4 -> x[24..31] at 96(DI)
	VPSRLDQ $8, X4, X6
	VPMOVSXBD X6, Y5
	VCVTDQ2PS Y5, Y5
	VFMADD231PS 96(DI), Y5, Y2

	// Multiply block sum Y2 by scale Y1 and accumulate into global sum Y0
	VFMADD231PS Y1, Y2, Y0

	ADDQ $18, SI
	ADDQ $128, DI
	SUBQ $32, CX
	JMP loop_q4_0

reduce_q4_0:
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VZEROUPPER
	MOVSS X0, ret+48(FP)
	RET


