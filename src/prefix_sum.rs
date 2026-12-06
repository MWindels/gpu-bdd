use std::mem::size_of;
use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{kernel, launch_bounds, launch_contract, gpu_assert, warp, thread, DisjointSlice};
use cuda_host::cuda_module;

use super::structures::cofactor::repeating_bits;

const PREFIX_SUM_BLOCK_SIZE: usize = 256;

/// TODO
fn assert_power_of_two(value: usize) {
    gpu_assert!(
        (value.trailing_zeros() + value.leading_zeros() + 1) as usize == 8 * size_of::<usize>(),
        "value must be a power of 2"
    );
}

/// TODO
fn prefix_sum_sweep_height(operands: usize) -> u32 {
    8 * const{size_of::<u32>() as u32} - operands.leading_zeros()
}

/// TODO
fn prefix_sum_is_low_thread(thread_id: usize, stride: usize) -> bool {
    thread_id % stride == 0
}

/// TODO
fn prefix_sum_is_high_thread(thread_id: usize, stride: usize) -> bool {
    thread_id % stride == stride - 1
}

/// TODO
fn prefix_sum_sweep(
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

            general_fn(stride, operands);

            block_synced = false;
        } else if grid_synced {
            general_fn(stride, operands);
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
    pub fn prefix_sum_up_sweep(in_level: &[u32], mut out_level: DisjointSlice<u32>, mut operands: DisjointSlice<usize>) {
        let thread_index = thread::index_1d();
        let thread_id = thread_index.get();

        let level_limit = prefix_sum_sweep_height(operands.len());

        let level = prefix_sum_sweep(
            in_level[0]..level_limit, &mut operands,
            |stride: usize, ops: &mut DisjointSlice<usize>| {
                if prefix_sum_is_high_thread(thread_id, stride) {
                    // SAFETY: Warp-level and block-level syncs (see prefix_sum_sweep) guard against races on this location.
                    let operand = unsafe{ops.get_unchecked_mut(thread_id)};

                    // Using repeating_bits is kludgy.  It's pure coincidence that it's spec'd for u32.
                    *operand += warp::shuffle_up_sync(repeating_bits(1, stride), *operand as u32, stride as u32) as usize;
                }
            },
            |stride: usize, ops: &mut DisjointSlice<usize>| {
                if prefix_sum_is_high_thread(thread_id, stride) {
                    // SAFETY: The structure of prefix_sum_sweep ensures synchronous stride access.
                    // In the block-level case, this is done by calling sync_threads.
                    // In the grid-level case, this is done by terminating the kernel.
                    let paired_value = *unsafe{ops.get_unchecked_mut(thread_id - (stride - 1))};
                    let operand = unsafe{ops.get_unchecked_mut(thread_id)};
                    
                    *operand += paired_value;
                }
            }
        );

        if thread_id == operands.len() - 1 {
            *(out_level.get_mut(thread_index).unwrap()) = if let Some(lvl) = level {lvl} else {level_limit};
        }
    }

    #[kernel]
    #[launch_bounds(PREFIX_SUM_BLOCK_SIZE as u32)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn prefix_sum_down_sweep(in_level: &[u32], mut out_level: DisjointSlice<u32>, mut operands: DisjointSlice<usize>) {
        let thread_index = thread::index_1d();
        let thread_id = thread_index.get();

        let level = prefix_sum_sweep(
            (0..=in_level[0]).rev(), &mut operands,
            |stride: usize, ops: &mut DisjointSlice<usize>| {
                if prefix_sum_is_low_thread(thread_id, stride) || prefix_sum_is_high_thread(thread_id, stride) {
                    // SAFETY: No data races because all threads accessing this location are now step-locked until the kernel ends.
                    let operand = unsafe{ops.get_unchecked_mut(thread_id)};

                    let paired_value = warp::shuffle_xor_sync(
                        repeating_bits((1 << (stride - 1)) | 1, stride),
                        *operand as u32,
                        stride as u32
                    ) as usize;

                    if prefix_sum_is_high_thread(thread_id, stride) {
                        // The high thread adds the paired value to its own.
                        *operand += paired_value;
                    } else {
                        // The low thread simply takes the paired value.
                        *operand = paired_value;
                    }
                }
            },
            |stride: usize, ops: &mut DisjointSlice<usize>| {
                if prefix_sum_is_low_thread(thread_id, stride) {
                    // SAFETY: Like in the up-sweep function, this stride will not be accessed by other threads.
                    let value = *unsafe{ops.get_unchecked_mut(thread_id)};

                    let sum = {
                        // SAFETY: As above, stride will not be accessed by other threads.
                        let paired_operand = unsafe{ops.get_unchecked_mut(thread_id + stride - 1)};

                        // Set the high value and return it.
                        *paired_operand += value;
                        *paired_operand
                    };

                    // This is effectively a swap from high to low, we recompute the high value to save a load.
                    // Rust doesn't let us hold two mutable references to operands simultaneously.
                    // SAFETY: As above.
                    let operand = unsafe{ops.get_unchecked_mut(thread_id)};
                    *operand = sum - value;
                }
            }
        );

        if thread_id == operands.len() - 1 {
            *(out_level.get_mut(thread_index).unwrap()) = if let Some(lvl) = level {lvl} else {0};
        }
    }
}

/// TODO
pub fn prefix_sum(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, operands: &mut Vec<usize>) -> Result<(), Box<dyn std::error::Error>> {
    let module = unsafe{kernels::load(&ctx)?};

    let original_operands_len = operands.len();
    let operands_len = 1usize << (8 * size_of::<usize>() - original_operands_len.leading_zeros() as usize);

    // Pad-out the operands up to the next power of 2.
    operands.append(&mut vec![0usize; operands_len - original_operands_len]);

    let launch_config = LaunchConfig1D::new(operands_len.div_ceil(PREFIX_SUM_BLOCK_SIZE) as u32, PREFIX_SUM_BLOCK_SIZE as u32, 0);

    let mut level: u32 = 0;

    while level < prefix_sum_sweep_height(operands_len) {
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

    if 0 < operands_len {
        // Set the last partial sum to 0.
        operands[operands_len - 1] = 0;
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

    Ok(())
}