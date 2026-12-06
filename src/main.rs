use std::mem::size_of;
use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, warp, thread, gpu_assert};
use cuda_host::cuda_module;

mod structures;
mod prefix_sum;

use structures::expression::PropositionalTree;
use structures::cofactor::Cofactor;

/*
#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, block = (32, 1, 1))]
    /// TODO
    pub fn cofactor_library(occurrence_idxes: &[usize], variable_ranges: &[usize], prop_tree: &[PropositionalTree]) {
        let variable = thread::blockIdx_x() as usize;
        let occurrence = thread::threadIdx_x() as usize;
        let resolution = thread::blockIdx_y() % 2 == 0;

        let variable_occurrences = variable_ranges[variable + 1] - variable_ranges[variable];

        if occurrence < variable_occurrences {
            let mut cofactor = Cofactor::new(&prop_tree[0]);

            cofactor.warp_simplify(occurrence_idxes[variable_ranges[variable] + occurrence], resolution, variable_occurrences, occurrence as u32);
        }
    }
}
*/

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    /*
    const N: usize = 1024;
    let a_host: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let b_host: Vec<f32> = (0..N).map(|i| (i * 2) as f32).collect();
    let pt_host: PropositionalTree  = PropositionalTree::new("");

    let a_dev = DeviceBuffer::from_host(&stream, &a_host)?;
    let b_dev = DeviceBuffer::from_host(&stream, &b_host)?;
    let mut c_dev = DeviceBuffer::<f32>::zeroed(&stream, N)?;
    let pt_dev = DeviceBuffer::<PropositionalTree>::from_host(&stream, &[pt_host])?;
    */

    let mut operands = Vec::<usize>::from([1, 2, 3, 4, 5, 6, 7, 8, 9]);

    prefix_sum::prefix_sum(&ctx, &stream, &mut operands)?;

    for elem in operands {
        println!("{}", elem)
    }

    /*
    // SAFETY: this package owns the embedded device bundle produced for the
    // kernels module above.
    let module = unsafe { kernels::load(&ctx)? };
    let prepared = module.prepare_vecadd(LaunchConfig1D::new((N as u32).div_ceil(256), 256, 0))?;
    module.vecadd(&stream, &prepared, &a_dev, &b_dev, &pt_dev, &mut c_dev)?;

    let c_host = c_dev.to_host_vec(&stream)?;
    let errors = (0..N)
        .filter(|&i| (c_host[i] - (a_host[i] + b_host[i])).abs() > 1e-5)
        .count();

    if errors == 0 {
        println!("PASSED: all {} elements correct", N);
    } else {
        eprintln!("FAILED: {} errors", errors);
        std::process::exit(1);
    }
    */

    Ok(())
}
