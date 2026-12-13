use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig2D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, gpu_printf};
use cuda_host::cuda_module;

mod structures;
mod prefix_sum;

use structures::expression::{Trit, PropositionalTree};
use structures::cofactor::Cofactor;
use prefix_sum::prefix_sum;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(domain = 2, block = (32, 2, 1))]
    /// TODO
    pub fn cofactor_library(occurrence_idxes: &[usize], variable_ranges: &[usize], prop_tree: &[PropositionalTree]) {
        let variable = thread::blockIdx_x() as usize;
        let occurrence = thread::threadIdx_x() as usize;
        let resolution = thread::threadIdx_y() % 2 == 0;

        let variable_occurrences = variable_ranges[variable + 1] - variable_ranges[variable];

        if occurrence < variable_occurrences {
            let occurrence_idx = occurrence_idxes[variable_ranges[variable] + occurrence];

            let mut cofactor = Cofactor::new(&prop_tree[0]);

            // Note: The variables declared here are for testing purposes only.
            let recording_thread = variable_occurrences == 3 && !resolution;
            let variable_id = match prop_tree[0].payload(occurrence_idx) {crate::structures::expression::Payload::Variable(id) => id, _ => 255};
            gpu_printf!("[var.occ.res: {}.{}.{}]  STARTING AT: [{}]\n", variable_id, occurrence, resolution, occurrence_idx);

            let canonical_thread_id = cofactor.warp_simplify(occurrence_idx, resolution, variable_occurrences, occurrence as u32);

            // Note: This too is only for testing purposes.
            if recording_thread && occurrence == canonical_thread_id as usize {
                for idx in 0..16 {
                    // These values match up with the internal representation cofactors use.
                    // I'm not sure what format specifiers are necessary to print out strings.
                    let value_str: u8 = if let Some(value) = cofactor.value(idx) {
                        match value {
                            Trit::Unknown => 1,
                            Trit::False => 2,
                            Trit::True => 3,
                        }
                    } else {
                        0
                    };

                    gpu_printf!("|({}): {}| ", idx, value_str);
                }

                gpu_printf!("\n");
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    //For future reference: DeviceBuffer::<u32>::zeroed(&stream, N)?;

    //TODO: what does cuda-oxide mean by: "this package owns the embedded device bundle produced for the kernels module above."
    let module = unsafe{kernels::load(&ctx)?};

    let prop_tree = PropositionalTree::new("");

    let mut occurrence_idxes: Vec<usize> = vec![];
    let mut variable_ranges: Vec<usize> = vec![];

    // Note: If we're just going to iterate over the prop tree on the host, then
    // there's little benefit to performing prefix sum on the device, lol.  Maybe
    // if we descend the branches of the prop tree on the device then we might have
    // an occurrence retrieval algorithm that uses O(log n) time rather than O(n).
    //
    // HERE'S AN IDEA: launch O(n) threads and ascend heap from bottom
    // make up two vectors: one of indices and one "null mask"
    // only threads operating on leftmost nodes write to the index vector
    // that is, when a thread is operating on a null node, it should check which child it is
    // right children should mark a "1" in their null mask, left children should continue to the parent
    // when a non-null node is reached, check if it is a variable or a literal (it cannot be an operator)
    // if it's a variable, record the index in the index vector
    // if it's a literal, mark a "1" in the null mask
    // this is O(log n) time
    //
    // we're counting variable occurrences, so each index (necessarily unique) represents a unique occurrence
    // now we need to eliminate the gaps in the index vector
    // these gaps are contiguous due to the tree structure of the prop-tree
    // we can perform a prefix sum over the null mask to figure out how far we need to move indices down the vector
    // we may need to drop the first index and append the inclusive sum at the end, however
    // the 1s in the null mask mean "pass over me"
    // this is O(log n) time
    //
    // then we can have a copy kernel take the index vector, the null mask, and the offset vector (prefix sum)
    // indices are written to thread_id - offset as long as the null mask is 0 for that thread!
    // this is O(1) time
    for variable in prop_tree.variables() {
        let mut occurrences: Vec<usize> = prop_tree.variable_occurrences(variable).collect();

        variable_ranges.push(occurrences.len());
        occurrence_idxes.append(&mut occurrences);
    }

    let range_end = prefix_sum(&ctx, &stream, &mut variable_ranges)?;
    variable_ranges.push(range_end);

    let occurrence_idxes_dev = DeviceBuffer::from_host(&stream, &occurrence_idxes)?;
    let variable_ranges_dev = DeviceBuffer::from_host(&stream, &variable_ranges)?;
    let prop_tree_dev = DeviceBuffer::from_host(&stream, &[prop_tree])?;

    let prepared = module.prepare_cofactor_library(LaunchConfig2D::new((variable_ranges.len() as u32 - 1, 1), (32, 2), 0))?;
    module.cofactor_library(&stream, &prepared, &occurrence_idxes_dev, &variable_ranges_dev, &prop_tree_dev)?;

    Ok(())
}
