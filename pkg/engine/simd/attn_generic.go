package simd

// AttentionQKT64Generic computes dot product Q . K_j * scale for all j in [0, limit).
// For j >= limit up to n, scores[j] is set to -1e9.
// q must have length 64, k must have length n * 64, scores must have length n.
func AttentionQKT64Generic(scores []float32, q []float32, k []float32, scale float32, n int, limit int) {
	for j := 0; j < limit; j++ {
		kVec := k[j*64 : (j+1)*64]
		var sum float32
		// 8-way unrolled dot product
		for d := 0; d < 64; d += 8 {
			sum += q[d+0]*kVec[d+0] +
				q[d+1]*kVec[d+1] +
				q[d+2]*kVec[d+2] +
				q[d+3]*kVec[d+3] +
				q[d+4]*kVec[d+4] +
				q[d+5]*kVec[d+5] +
				q[d+6]*kVec[d+6] +
				q[d+7]*kVec[d+7]
		}
		scores[j] = sum * scale
	}
	for j := limit; j < n; j++ {
		scores[j] = -1e9
	}
}

// AttentionPV64Generic computes out = sum_{j=0}^{limit-1} scores[j] * V_j.
// out must have length 64, v must have length limit * 64, scores must have length limit.
func AttentionPV64Generic(out []float32, scores []float32, v []float32, limit int) {
	clear(out[:64])
	for j := 0; j < limit; j++ {
		pj := scores[j]
		if pj == 0 {
			continue
		}
		vVec := v[j*64 : (j+1)*64]
		for d := 0; d < 64; d += 8 {
			out[d+0] += pj * vVec[d+0]
			out[d+1] += pj * vVec[d+1]
			out[d+2] += pj * vVec[d+2]
			out[d+3] += pj * vVec[d+3]
			out[d+4] += pj * vVec[d+4]
			out[d+5] += pj * vVec[d+5]
			out[d+6] += pj * vVec[d+6]
			out[d+7] += pj * vVec[d+7]
		}
	}
}
