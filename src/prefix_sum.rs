use std::mem::size_of;
use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{kernel, launch_bounds, launch_contract, gpu_assert, warp, thread, DisjointSlice};
use cuda_host::cuda_module;

use super::structures::cofactor::repeating_bits;

const PREFIX_SUM_BLOCK_SIZE: usize = 256;

/// Checks whether the value supplied is a power of 2.
fn assert_power_of_two(value: usize) {
    gpu_assert!(
        (value.trailing_zeros() + value.leading_zeros() + 1) as usize == 8 * size_of::<usize>(),
        "value must be a power of 2"
    );
}

/// Computes the maximum height/depth of a sweep phase for some number of operands.
/// Assumes that the number of operands is a power of 2.
fn sweep_height(operands: usize) -> u32 {
    8 * const{size_of::<usize>() as u32} - operands.leading_zeros()
}

/// Returns the ID of the thread operating on the stride-low operand of the given thread's stride.
fn low_thread(thread_id: usize, stride: usize) -> usize {
    thread_id - (thread_id % stride) + stride / 2 - 1
}

/// Predicate used to check whether a thread is operating on its stride's stride-low operand.
fn is_low_thread(thread_id: usize, stride: usize) -> bool {
    thread_id == low_thread(thread_id, stride)
}

/// Returns the ID of the thread operating on the stride-high operand of the given thread's stride.
fn high_thread(thread_id: usize, stride: usize) -> usize {
    thread_id - (thread_id % stride) + stride - 1
}

/// Predicate used to check whether a thread is operating on its stride's stride-high operand.
fn is_high_thread(thread_id: usize, stride: usize) -> bool {
    thread_id == high_thread(thread_id, stride)
}

/// Computes a mask covering the threads operating on stride-high and stride-low operands in a warp.
fn high_low_mask(thread_id: usize, stride: usize) -> u32 {
    // Using repeating_bits is kludgy.  It's pure coincidence that it's spec'd for u32.
    repeating_bits((1 << (low_thread(thread_id, stride) % stride)) | (1 << (high_thread(thread_id, stride) % stride)), stride)
}

/// Computes a mask covering all threads in a warp which operate on an operand
/// which exists.  This operation is non-diverging for threads in the same warp.
fn operands_mask(thread_id: usize, operands: usize) -> u32 {
    let warp_id = thread_id / 32;
    let total_warps = operands / 32;

    if warp_id < total_warps {
        !0u32
    } else if warp_id == total_warps {
        (1u32 << (operands % 32)) - 1
    } else {
        0u32
    }
}

/// A generic implementation of the up and down sweep phases of prefix
/// summation.  Performs some synchronization and shared functionality.
fn sweep(
    mut levels: impl Iterator<Item = u32>, operands: &mut DisjointSlice<usize>,
    mut warp_fn: impl FnMut(usize, &mut DisjointSlice<usize>),
    mut general_fn: impl FnMut(usize, &mut DisjointSlice<usize>)
) -> Option<u32> {
    assert_power_of_two(operands.len());

    let mut block_synced = true;
    let mut grid_synced = true;

    while let Some(level) = levels.next() {
        let stride = 2usize.pow(level);

        if stride <= 32 {
            if !block_synced {
                thread::sync_threads();
                block_synced = true;
            }

            warp_fn(stride, operands);
        } else if stride <= PREFIX_SUM_BLOCK_SIZE {
            thread::sync_threads();

            // TODO: We could take a separate block_fn and grid_fn rather than the general_fn.
            // That way the block-level code could leverage shared memory where it makes sense to do so.
            general_fn(stride, operands);

            block_synced = false;
        } else if grid_synced {
            general_fn(stride, operands);

            return levels.next();
        } else {
            return Some(level);
        }

        grid_synced = false;
    }

    None
}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(PREFIX_SUM_BLOCK_SIZE as u32)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    /// Performs the up-sweep phase of data-parallel prefix summation on the GPU.
    pub fn prefix_sum_up_sweep(in_level: &[u32], mut out_level: DisjointSlice<u32>, mut operands: DisjointSlice<usize>) {
        let thread_index = thread::index_1d();
        let thread_id = thread_index.get();

        let level_limit = sweep_height(operands.len());

        let level = sweep(
            in_level[0]..level_limit, &mut operands,
            |stride: usize, ops: &mut DisjointSlice<usize>| {
                if thread_id < ops.len() {
                    if is_low_thread(thread_id, stride) || is_high_thread(thread_id, stride) {
                        let low = low_thread(thread_id, stride);
                        let high = high_thread(thread_id, stride);
                        let exchange_mask = high_low_mask(thread_id, stride);
                        let active_mask = operands_mask(thread_id, ops.len());

                        // SAFETY: Warp-level and block-level syncs (see the sweep function) guard against races on this location.
                        let operand = unsafe{ops.get_unchecked_mut(thread_id)};

                        let paired_value = warp::shuffle_up_sync(
                            exchange_mask & active_mask,
                            *operand as u32,
                            (high - low) as u32
                        ) as usize;

                        if is_high_thread(thread_id, stride) {
                            *operand += paired_value;
                        }
                    }
                }
            },
            |stride: usize, ops: &mut DisjointSlice<usize>| {
                if thread_id < ops.len() && is_high_thread(thread_id, stride) {
                    let low = low_thread(thread_id, stride);
                    let high = high_thread(thread_id, stride);

                    // SAFETY: The structure of the sweep function ensures synchronous stride access.
                    // In the block-level case, this is done by calling sync_threads.
                    // In the grid-level case, this is done by terminating the kernel.
                    let low_value = *unsafe{ops.get_unchecked_mut(low)};
                    let high_operand = unsafe{ops.get_unchecked_mut(high)};

                    *high_operand += low_value;
                }
            }
        );

        if thread_id == 0 {
            *(out_level.get_mut(thread_index).unwrap()) = if let Some(lvl) = level {lvl} else {level_limit};
        }
    }

    #[kernel]
    #[launch_bounds(PREFIX_SUM_BLOCK_SIZE as u32)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    /// Performs the down-sweep phase of data-parallel prefix summation on the GPU.
    pub fn prefix_sum_down_sweep(in_level: &[u32], mut out_level: DisjointSlice<u32>, mut operands: DisjointSlice<usize>) {
        let thread_index = thread::index_1d();
        let thread_id = thread_index.get();

        let level = sweep(
            (1..=in_level[0]).rev(), &mut operands,
            |stride: usize, ops: &mut DisjointSlice<usize>| {
                if thread_id < ops.len() {
                    if is_low_thread(thread_id, stride) || is_high_thread(thread_id, stride) {
                        let low = low_thread(thread_id, stride);
                        let high = high_thread(thread_id, stride);
                        let exchange_mask = high_low_mask(thread_id, stride);
                        let active_mask = operands_mask(thread_id, ops.len());

                        // SAFETY: No data races because all threads accessing this location are now step-locked until the kernel ends.
                        let operand = unsafe{ops.get_unchecked_mut(thread_id)};

                        let paired_value = warp::shuffle_xor_sync(
                            exchange_mask & active_mask,
                            *operand as u32,
                            (high - low) as u32
                        ) as usize;

                        if is_high_thread(thread_id, stride) {
                            // The high thread adds the paired value to its own.
                            *operand += paired_value;
                        } else {
                            // The low thread simply takes the paired value.
                            *operand = paired_value;
                        }
                    }
                }
            },
            |stride: usize, ops: &mut DisjointSlice<usize>| {
                if thread_id < ops.len() && is_high_thread(thread_id, stride) {
                    let low = low_thread(thread_id, stride);
                    let high = high_thread(thread_id, stride);

                    // SAFETY: Like in the up-sweep function, this stride will not be accessed by other threads.
                    let low_value = *unsafe{ops.get_unchecked_mut(low)};

                    let sum = {
                        // SAFETY: As above, stride will not be accessed by other threads.
                        let high_operand = unsafe{ops.get_unchecked_mut(high)};

                        // Set the high operand to the sum of the low and high values and return it.
                        *high_operand += low_value;
                        *high_operand
                    };

                    // This is effectively a swap from high to low, but we recompute the high value to save a load.
                    // Note that Rust doesn't let us hold two mutable references to operands simultaneously.
                    // SAFETY: As above.
                    let low_operand = unsafe{ops.get_unchecked_mut(low)};
                    *low_operand = sum - low_value;
                }
            }
        );

        if thread_id == 0 {
            *(out_level.get_mut(thread_index).unwrap()) = if let Some(lvl) = level {lvl} else {0};
        }
    }
}

/// Performs (exclusive) prefix sum on a vector of integers using the GPU.
/// The element-wise prefix sums are returned in the original vector.  The
/// full-vector (inclusive) sum is also returned as a byproduct of the operation.
pub fn prefix_sum(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, operands: &mut Vec<usize>) -> Result<usize, Box<dyn std::error::Error>> {
    // SAFETY: According to cuda-oxide, this is safe because this package owns the
    // "embedded device bundle" which will be produced for this file's "kernels" module.
    let module = unsafe{kernels::load(&ctx)?};

    let original_operands_len = operands.len();
    let operands_len = 1usize << (8 * size_of::<usize>() - original_operands_len.leading_zeros() as usize);

    // Pad-out the operands up to the next power of 2.
    operands.append(&mut vec![0usize; operands_len - original_operands_len]);

    let launch_config = LaunchConfig1D::new(operands_len.div_ceil(PREFIX_SUM_BLOCK_SIZE) as u32, PREFIX_SUM_BLOCK_SIZE as u32, 0);

    let mut level: u32 = 1;

    while level < sweep_height(operands_len) {
        // Get arguments ready for the device.
        let level_in_dev = DeviceBuffer::from_host(stream, &[level])?;
        let mut level_out_dev = DeviceBuffer::<u32>::zeroed(stream, 1)?;
        let mut operands_dev = DeviceBuffer::from_host(stream, operands)?;

        // Perform the up-sweep.
        let prepared = module.prepare_prefix_sum_up_sweep(launch_config)?;
        module.prefix_sum_up_sweep(stream, &prepared, &level_in_dev, &mut level_out_dev, &mut operands_dev)?;

        // Bring results back from the device.
        level = level_out_dev.to_host_vec(stream)?[0];
        *operands = operands_dev.to_host_vec(stream)?;
    }

    let mut inclusive_sum: usize = 0;

    if 0 < operands_len {
        let last_operand = &mut operands[operands_len - 1];

        // Save the value of the last partial (the full-vector inclusive sum) and set the original to 0.
        // This last zero will propagate its way to the beginning of the vector during the down-sweep.
        inclusive_sum = *last_operand;
        *last_operand = 0;

        level -= 1;
    }

    while 0 < level {
        // Prep the arguments.
        let level_in_dev = DeviceBuffer::from_host(stream, &[level])?;
        let mut level_out_dev = DeviceBuffer::<u32>::zeroed(stream, 1)?;
        let mut operands_dev = DeviceBuffer::from_host(stream, operands)?;

        // Perform the down-sweep.
        let prepared = module.prepare_prefix_sum_down_sweep(launch_config)?;
        module.prefix_sum_down_sweep(stream, &prepared, &level_in_dev, &mut level_out_dev, &mut operands_dev)?;

        // Recover the results from the device.
        level = level_out_dev.to_host_vec(stream)?[0];
        *operands = operands_dev.to_host_vec(stream)?;
    }

    // Remove the extra elements added to ease processing.
    operands.truncate(original_operands_len);

    Ok(inclusive_sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sequential implementation of prefix sum.  Used as ground truth for testing.
    fn sequential_prefix_sum(operands: &mut Vec<usize>) -> usize {
        let mut acc: usize = 0;

        for op in operands.iter_mut() {
            let prev = *op;
            *op = acc;

            acc += prev;
        }

        acc
    }

    #[test]
    fn test_prefix_sum() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();

        let test_inputs: Vec<Vec<usize>> = vec![
            vec![],
            vec![1],
            (1..10).collect(),
            (0..32).collect(),
            (10..100).collect(),
            (0..PREFIX_SUM_BLOCK_SIZE).collect(),
            (100..1000).collect(),
            (0..2usize.pow(16)).collect()
        ];

        let results: Vec<((Vec<usize>, usize), (Vec<usize>, usize))> = test_inputs.iter().map(|input| {
            let mut excl_sums = input.clone();
            let mut true_excl_sums = input.clone();

            let incl_sum = prefix_sum(&ctx, &stream, &mut excl_sums).unwrap();
            let true_incl_sum = sequential_prefix_sum(&mut true_excl_sums);

            (
                (excl_sums, incl_sum),
                (true_excl_sums, true_incl_sum)
            )
        }).collect();

        for ((excl_sums, incl_sum), (true_excl_sums, true_incl_sum)) in results {
            assert_eq!(excl_sums.len(), true_excl_sums.len(), "number of exclusive sums does not match: computed {} sums, expected {} sums", excl_sums.len(), true_excl_sums.len());

            for idx in 0..excl_sums.len() {
                let computed = excl_sums[idx];
                let expected = true_excl_sums[idx];

                assert_eq!(computed, expected, "exclusive sums at index {} do not match: computed {}, expected {}", idx, computed, expected);
            }

            assert_eq!(incl_sum, true_incl_sum, "inclusive sums do not match: computed {}, expected {}", incl_sum, true_incl_sum);
        }
    }
}