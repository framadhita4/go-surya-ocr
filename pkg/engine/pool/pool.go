package pool

import (
	"runtime"
	"sync"
)

// Job defines a single parallel range slice to execute.
type Job struct {
	Fn    func(start, end int)
	Start int
	End   int
	Wg    *sync.WaitGroup
}

// Worker is a persistent background goroutine waiting for jobs.
type Worker struct {
	TaskCh chan Job
}

// WorkerPool is a persistent zero-allocation thread pool sized to GOMAXPROCS.
type WorkerPool struct {
	workers []*Worker
}

var (
	globalPoolMu   sync.Mutex
	globalPool     *WorkerPool
	globalPoolOnce sync.Once
)

// GetGlobalPool returns the singleton process-wide persistent worker pool.
// Background workers are spawned once on first access and persist for the process lifetime.
func GetGlobalPool() *WorkerPool {
	globalPoolOnce.Do(func() {
		numWorkers := runtime.GOMAXPROCS(0)
		if numWorkers < 1 {
			numWorkers = 1
		}
		bgWorkers := numWorkers - 1
		workers := make([]*Worker, bgWorkers)
		for i := 0; i < bgWorkers; i++ {
			w := &Worker{
				TaskCh: make(chan Job, 1),
			}
			go func(worker *Worker) {
				for job := range worker.TaskCh {
					job.Fn(job.Start, job.End)
					job.Wg.Done()
				}
			}(w)
			workers[i] = w
		}
		globalPool = &WorkerPool{workers: workers}
	})
	return globalPool
}

// ParallelFor chunks the index range [0, n) across CPU cores using the persistent worker pool.
//
// Key performance characteristics:
//  1. Calling thread executes chunk 0 directly (zero dispatch latency).
//  2. Background workers execute chunks 1..K in parallel.
//  3. Slices smaller than minPerWorker run synchronously in the caller.
//  4. Zero heap allocations and zero runtime.goexit / runtime.newproc scheduler churn.
func ParallelFor(n, minPerWorker int, fn func(start, end int)) {
	numWorkers := runtime.GOMAXPROCS(0)
	if n < minPerWorker || numWorkers <= 1 {
		fn(0, n)
		return
	}

	needed := (n + minPerWorker - 1) / minPerWorker
	if needed < 1 {
		needed = 1
	}
	if needed > numWorkers {
		needed = numWorkers
	}
	if needed == 1 {
		fn(0, n)
		return
	}

	globalPoolMu.Lock()
	p := GetGlobalPool()
	numBg := needed - 1
	if numBg > len(p.workers) {
		numBg = len(p.workers)
	}

	chunkSize := (n + needed - 1) / needed
	var wg sync.WaitGroup
	if numBg > 0 {
		wg.Add(numBg)
		for i := 0; i < numBg; i++ {
			start := (i + 1) * chunkSize
			end := start + chunkSize
			if end > n {
				end = n
			}
			p.workers[i].TaskCh <- Job{
				Fn:    fn,
				Start: start,
				End:   end,
				Wg:    &wg,
			}
		}
	}
	globalPoolMu.Unlock()

	// Calling thread executes chunk 0 while background workers run
	end0 := chunkSize
	if end0 > n {
		end0 = n
	}
	fn(0, end0)

	if numBg > 0 {
		wg.Wait()
	}
}
