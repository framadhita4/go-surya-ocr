//go:build amd64

#include "textflag.h"

// func attentionQKT64AVX2(scores []float32, q []float32, k []float32, scale float32, n int, limit int)
TEXT ·attentionQKT64AVX2(SB), NOSPLIT, $0-96
	MOVQ scores_base+0(FP), DI    // DI = &scores[0]
	MOVQ q_base+24(FP), AX        // AX = &q[0]
	MOVQ k_base+48(FP), SI        // SI = &k[0]
	MOVQ limit+88(FP), CX         // CX = limit
	MOVQ n+80(FP), R8             // R8 = n

	// Load scale and pre-multiply Q by scale into Y8..Y15
	VBROADCASTSS scale+72(FP), Y0
	VMULPS 0(AX), Y0, Y8
	VMULPS 32(AX), Y0, Y9
	VMULPS 64(AX), Y0, Y10
	VMULPS 96(AX), Y0, Y11
	VMULPS 128(AX), Y0, Y12
	VMULPS 160(AX), Y0, Y13
	VMULPS 192(AX), Y0, Y14
	VMULPS 224(AX), Y0, Y15

loop_qkt:
	CMPQ CX, $0
	JLE tail_causal

	VMOVUPS 0(SI), Y0
	VMULPS Y8, Y0, Y0

	VMOVUPS 32(SI), Y1
	VFMADD231PS Y9, Y1, Y0

	VMOVUPS 64(SI), Y2
	VFMADD231PS Y10, Y2, Y0

	VMOVUPS 96(SI), Y3
	VFMADD231PS Y11, Y3, Y0

	VMOVUPS 128(SI), Y4
	VFMADD231PS Y12, Y4, Y0

	VMOVUPS 160(SI), Y5
	VFMADD231PS Y13, Y5, Y0

	VMOVUPS 192(SI), Y6
	VFMADD231PS Y14, Y6, Y0

	VMOVUPS 224(SI), Y7
	VFMADD231PS Y15, Y7, Y0

	// Y0 now has 8 partial sums; reduce to scalar X0
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0

	MOVSS X0, 0(DI)

	ADDQ $4, DI
	ADDQ $256, SI
	SUBQ $1, CX
	SUBQ $1, R8
	JMP loop_qkt

tail_causal:
	CMPQ R8, $0
	JLE done_qkt

	MOVL $0xCE6E6B28, BX // float32(-1e9)
	MOVL BX, 0(DI)
	ADDQ $4, DI
	SUBQ $1, R8
	JMP tail_causal

done_qkt:
	VZEROUPPER
	RET

// func attentionPV64AVX2(out []float32, scores []float32, v []float32, limit int)
TEXT ·attentionPV64AVX2(SB), NOSPLIT, $0-80
	MOVQ out_base+0(FP), DI       // DI = &out[0]
	MOVQ scores_base+24(FP), DX   // DX = &scores[0]
	MOVQ v_base+48(FP), SI        // SI = &v[0]
	MOVQ limit+72(FP), CX         // CX = limit

	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
	VXORPS Y8, Y8, Y8

loop_pv:
	CMPQ CX, $0
	JLE done_pv

	VBROADCASTSS 0(DX), Y0

	VFMADD231PS 0(SI), Y0, Y1
	VFMADD231PS 32(SI), Y0, Y2
	VFMADD231PS 64(SI), Y0, Y3
	VFMADD231PS 96(SI), Y0, Y4
	VFMADD231PS 128(SI), Y0, Y5
	VFMADD231PS 160(SI), Y0, Y6
	VFMADD231PS 192(SI), Y0, Y7
	VFMADD231PS 224(SI), Y0, Y8

	ADDQ $4, DX
	ADDQ $256, SI
	SUBQ $1, CX
	JMP loop_pv

done_pv:
	VMOVUPS Y1, 0(DI)
	VMOVUPS Y2, 32(DI)
	VMOVUPS Y3, 64(DI)
	VMOVUPS Y4, 96(DI)
	VMOVUPS Y5, 128(DI)
	VMOVUPS Y6, 160(DI)
	VMOVUPS Y7, 192(DI)
	VMOVUPS Y8, 224(DI)
	VZEROUPPER
	RET
