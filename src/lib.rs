#![deny(missing_docs)]

//! This crate provides a DSL for pipelining data processing over multiple threads.
//! Pipelining takes several stages of (sequential) data processing, and runs each stage in parallel.
//! For example, consider the following scenario:
//!
//! ```rust
//! # fn foo(x: (), k: i32) -> ((), i32) { ((), 0) } fn bar(x: ()) {} fn baz(x: ()) {}
//! # let items = vec![(); 64];
//! let mut k = 0;
//! items.into_iter().map(|x| {
//!     let a;
//!     (a, k) = foo(x, k);
//!     let b = bar(a);
//!     let c = baz(b);
//! }).collect::<Vec<_>>();
//! ```
//!
//! Naively paralellizing the entire loop body (for example, with rayon) does not work,
//! because every iteration of the loop depends on the previous iteration through the variable `k`.
//! Additionally, doing this may be undesirable.
//! For example, if `baz` is a task that runs on the GPU and uses all available GPU memory, running
//! `baz` at the full paralellism available on the CPU will cause OOM crashes on the GPU.
//!
//! Linepipe instead allows us to paralellize `foo`, `bar`, and `baz` separately:
//!
//! ```rust
//! # use linepipe::*;
//! # fn foo(x: (), k: i32) -> ((), i32) { ((), 0) } fn bar(x: ()) {} fn batch_baz(x: Vec<()>) -> Vec<()> { x }
//! # let items = vec![(); 64];
//! let mut k = 0;
//! scope(|scope| {
//!     items.pipeline()
//!         // Sequential map that allows mutating k
//!         .seq_map(|x| {
//!             let a;
//!             (a, k) = foo(x, k);
//!             a
//!         })
//!
//!         // Parallel bar running on all remaining threads.
//!         .par_map(ThreadCount::Fill(1), |x| bar(x))
//!
//!         // Sequentially run baz on batches of up to 8 items at a time.
//!         .batch_seq_map(8, batch_baz)
//!
//!         // Re-order buffer so that items appear in the original order.
//!         .reorder()
//!         .into_iter(scope)
//!         .collect::<Vec<_>>()
//! });
//! ```
//!
//! This allows foo to run sequentially over the ordered inputs,
//! allows bar to run on all remaining available CPU cores,
//! and allows us to run `baz` on batches of 8 on the GPU.
use std::collections::BTreeMap;

use crossbeam::channel::{Receiver, bounded, unbounded};
pub use rayon::{Scope, scope};

/// Specifies the thread count for a parallel pipeline stage.
#[derive(Copy, Clone, Debug)]
pub enum ThreadCount {
    /// Pipeline stage always runs at the specified number of threads.
    Fixed(usize),

    /// Pipeline stage runs on at least one thread, but will use more threads to fill up the rayon pool.
    /// Threads are distributed by weight. For example, if the pipeline uses `[Fill(1), Fill(2)]`,
    /// the first will receive 1/3 of the remaining threads, and the second 2/3 of the remaining threads.
    /// If all pipeline stages use `Fill(1)`, threads are distributed equally.
    Fill(usize),
}

/// Marker type indicating that the pipeline is ordered.
pub struct Ordered;

/// Marker type indicating that the pipeline is unordered.
pub struct Unordered;

/// This trait is used to require pipeline ordering for an operation.
/// It has a custom diagnostic to improve error messages.
#[diagnostic::on_unimplemented(message = "Pipeline must be ordered", label = "Insert a call to pipeline.reorder()")]
pub trait RequireOrdered {}

impl RequireOrdered for Ordered {}

/// This trait is used to require pipeline un-ordered pipeline state for an operation.
/// It has a custom diagnostic to improve error messages.
#[diagnostic::on_unimplemented(
    message = "Unordered variant used unnecessarily",
    label = "Remove or use the ordered variant"
)]
pub trait RequireUnordered {}

impl RequireUnordered for Unordered {}

/// Implemented for all types that allow conversion into pipelines.
pub trait IntoPipeline<'scope> {
    /// The type of the items that will be in the pipeline.
    type Output;

    /// Whether the pipeline will be ordered.
    /// Should be one of [`Ordered`] or [`Unordered`].
    type Ordering;

    /// Creates a pipeline.
    fn pipeline(self) -> impl Pipelined<'scope, Output = Self::Output, Ordering = Self::Ordering>;
}

/// A data processing pipeline.
///
/// The pipeline has a notion of *ordering*: the order in which items were taken from the source.
/// Operations do not preserve ordering, unless otherwise specified.
/// All operations do perform bookkeeping to make it possible to restore the original ordering at any point.
/// Re-order buffers can be inserted with [`Self::reorder`].
/// This will add an unbounded reordering buffer to the pipeline, that will hold items until they can
/// be output in original order.
pub trait Pipelined<'scope>: Sized {
    /// The output type of the pipeline
    type Output;

    /// The state of the pipeline ordering. May be either [`Ordered`] or [`Unordered`].
    type Ordering;

    /// Sets the output buffer size of this pipeline stage.
    /// This is the maximum amount of items that will be processed and buffered while
    /// waiting for the next stage to consume an item.
    fn buffer_size(self, size: usize) -> Self;

    /// Maps each item in the pipeline with `f`, sequentially on a single thread.
    /// Ordering is preserved by definition.
    fn seq_map<F>(self, f: F) -> SeqMap<Self, F> {
        SeqMap {
            pipeline: self,
            f,
            channel_cap: 32,
        }
    }

    /// Maps each item in the pipeline with `f`, in parallel on multiple threads at the same time.
    /// Ordering is not preserved.
    fn par_map<F>(self, thread_count: ThreadCount, f: F) -> ParMap<Self, F> {
        ParMap {
            pipeline: self,
            f,
            thread_count,
            channel_cap: 32,
        }
    }

    /// Maps each item in the pipeline with `f`, in parallel on multiple threads at the same time.
    /// For each thread, `init` is called. The value returned by it is passed to each map function as mutable state.
    /// Ordering is not preserved.
    fn par_map_init<I, F>(self, thread_count: ThreadCount, init: I, f: F) -> ParMapInit<Self, I, F> {
        ParMapInit {
            pipeline: self,
            init,
            f,
            thread_count,
            channel_cap: 32,
        }
    }

    /// Maps batches of items in the pipeline with `f`, sequentially on a single thread.
    /// Ordering is only preserved if the pipeline was already ordered.
    ///
    /// If the pipeline was not ordered, batches themselves are unordered as well.
    fn batch_seq_map<F>(self, batch_size: usize, f: F) -> BatchSeqMap<Self, F> {
        BatchSeqMap {
            pipeline: self,
            f,
            batch_size,
            channel_cap: 32,
        }
    }

    /// Buffers and reorders items so they appear in original order.
    fn reorder(self) -> Reorder<Self>
    where
        Self::Ordering: RequireUnordered,
    {
        Reorder {
            pipeline: self,
            channel_cap: 32,
        }
    }

    /// Collects the [`ThreadCount`] of every stage in the pipeline into the `counts` vector.
    fn collect_thread_counts(&self, counts: &mut Vec<ThreadCount>);

    /// Spawns all pipeline threads.
    /// Returns a receiver that will receive output items from processing.
    ///
    /// Prefer using [`Self::into_iter`] or [`Self::into_iter_unordered`] when possible.
    fn spawn(self, scope: &Scope<'scope>, thread_counts: &[usize]) -> IndexedReceiver<Self::Output>;

    /// Returns an iterator that iterates over the outputs.
    ///
    /// Only available on ordered pipelines.
    /// For unordered pipelines, use [`Self::into_iter_unordered`] if ordering is not required,
    /// or call [`Self::reorder`] to reorder the pipeline.
    fn into_iter(self, scope: &Scope<'scope>) -> impl Iterator<Item = Self::Output>
    where
        Self::Ordering: RequireOrdered,
    {
        let mut counts = Vec::new();
        self.collect_thread_counts(&mut counts);
        let thread_counts = resolve_thread_counts(&counts);
        self.spawn(scope, &thread_counts).into_iter().map(|(_, x)| x)
    }

    /// Returns an iterator that iterates over the outputs.
    fn into_iter_unordered(self, scope: &Scope<'scope>) -> impl Iterator<Item = Self::Output>
    where
        Self::Ordering: RequireUnordered,
    {
        let mut counts = Vec::new();
        self.collect_thread_counts(&mut counts);
        let thread_counts = resolve_thread_counts(&counts);
        self.spawn(scope, &thread_counts).into_iter().map(|(_, x)| x)
    }
}

fn resolve_thread_counts(counts: &[ThreadCount]) -> Vec<usize> {
    let total_threads = rayon::current_num_threads();
    let min_required = counts
        .iter()
        .map(|item| match item {
            ThreadCount::Fixed(n) => *n,
            ThreadCount::Fill(_) => 1,
        })
        .sum::<usize>();
    let mut num_fill = counts
        .iter()
        .map(|item| match item {
            ThreadCount::Fixed(_) => 0,
            ThreadCount::Fill(n) => *n,
        })
        .sum::<usize>();

    let Some(mut remaining) = total_threads.checked_sub(min_required) else {
        panic!("Not enough threads in pool: pipeline requires at least {min_required} threads");
    };

    counts
        .iter()
        .map(|count| match count {
            ThreadCount::Fixed(n) => *n,
            ThreadCount::Fill(n) => {
                let num = (remaining * n) / num_fill;
                remaining -= num;
                num_fill -= *n;
                1 + num
            },
        })
        .collect()
}

type IndexedReceiver<T> = Receiver<(usize, T)>;

/// A pipeline input source that is derived from an iterator.
struct IterSource<I> {
    iter: I,
    channel_cap: usize,
}

impl<'scope, T: Send, I: IntoIterator<Item = T>> IntoPipeline<'scope> for I
where
    I::IntoIter: Send + 'scope,
{
    type Ordering = Ordered;
    type Output = T;

    fn pipeline(self) -> impl Pipelined<'scope, Output = T, Ordering = Ordered> {
        IterSource {
            iter: self.into_iter(),
            channel_cap: 4,
        }
    }
}

impl<'scope, I: Iterator + Send + 'scope> Pipelined<'scope> for IterSource<I>
where
    I::Item: Send,
{
    type Output = I::Item;
    type Ordering = Ordered;

    fn spawn(self, scope: &Scope<'scope>, _thread_counts: &[usize]) -> IndexedReceiver<Self::Output> {
        let (send, recv) = bounded(self.channel_cap);
        scope.spawn(move |_| {
            for (index, item) in self.iter.enumerate() {
                match send.send((index, item)) {
                    Ok(_) => (),
                    Err(_) => return,
                }
            }
        });

        recv
    }

    fn collect_thread_counts(&self, counts: &mut Vec<ThreadCount>) {
        counts.push(ThreadCount::Fixed(1));
    }

    fn buffer_size(mut self, size: usize) -> Self {
        self.channel_cap = size;
        self
    }
}

/// A pipeline stage that maps each individual item sequentially.
pub struct SeqMap<P, F> {
    pipeline: P,
    f: F,
    channel_cap: usize,
}

impl<'scope, T, P: Pipelined<'scope>, F: FnMut(P::Output) -> T> Pipelined<'scope> for SeqMap<P, F>
where
    F: Send + 'scope,
    T: Send + 'scope,
    P::Output: Send + 'scope,
{
    type Output = T;
    type Ordering = P::Ordering;

    fn spawn(mut self, scope: &Scope<'scope>, thread_counts: &[usize]) -> IndexedReceiver<Self::Output> {
        let inner = self.pipeline.spawn(scope, &thread_counts[1..]);
        let (send, recv) = bounded(self.channel_cap);
        scope.spawn(move |_| {
            while let Ok((index, item)) = inner.recv() {
                match send.send((index, (self.f)(item))) {
                    Ok(_) => (),
                    Err(_) => return,
                }
            }
        });

        recv
    }

    fn collect_thread_counts(&self, counts: &mut Vec<ThreadCount>) {
        counts.push(ThreadCount::Fixed(1));
        self.pipeline.collect_thread_counts(counts);
    }

    fn buffer_size(mut self, size: usize) -> Self {
        self.channel_cap = size;
        self
    }
}

/// A pipeline stage that maps items in parallel.
pub struct ParMap<P, F> {
    pipeline: P,
    f: F,
    channel_cap: usize,
    thread_count: ThreadCount,
}

impl<'scope, T, P: Pipelined<'scope>, F: Fn(P::Output) -> T> Pipelined<'scope> for ParMap<P, F>
where
    F: Send + Clone + 'scope,
    T: Send + 'scope,
    P::Output: Send + 'scope,
{
    type Output = T;
    type Ordering = Unordered;

    fn spawn(self, scope: &Scope<'scope>, thread_counts: &[usize]) -> IndexedReceiver<Self::Output> {
        let inner = self.pipeline.spawn(scope, &thread_counts[1..]);
        let (send, recv) = unbounded();

        for _ in 0..thread_counts[0] {
            let inner = inner.clone();
            let send = send.clone();
            let f = self.f.clone();
            scope.spawn(move |_| {
                while let Ok((index, item)) = inner.recv() {
                    match send.send((index, f(item))) {
                        Ok(_) => (),
                        Err(_) => return,
                    }
                }
            });
        }

        recv
    }

    fn collect_thread_counts(&self, counts: &mut Vec<ThreadCount>) {
        counts.push(self.thread_count);
        self.pipeline.collect_thread_counts(counts);
    }

    fn buffer_size(mut self, size: usize) -> Self {
        self.channel_cap = size;
        self
    }
}

/// A pipeline stage that maps items in parallel, with initialized state.
pub struct ParMapInit<P, I, F> {
    pipeline: P,
    init: I,
    f: F,
    channel_cap: usize,
    thread_count: ThreadCount,
}

impl<'scope, T, P: Pipelined<'scope>, S, I: Fn() -> S, F: Fn(&mut S, P::Output) -> T> Pipelined<'scope> for ParMapInit<P, I, F>
where
    F: Send + Clone + 'scope,
    I: Send + Clone + 'scope,
    T: Send + 'scope,
    P::Output: Send + 'scope,
{
    type Output = T;
    type Ordering = Unordered;

    fn spawn(self, scope: &Scope<'scope>, thread_counts: &[usize]) -> IndexedReceiver<Self::Output> {
        let inner = self.pipeline.spawn(scope, &thread_counts[1..]);
        let (send, recv) = unbounded();

        for _ in 0..thread_counts[0] {
            let inner = inner.clone();
            let send = send.clone();
            let f = self.f.clone();
            let init = self.init.clone();
            scope.spawn(move |_| {
                let mut state = init();
                while let Ok((index, item)) = inner.recv() {
                    match send.send((index, f(&mut state, item))) {
                        Ok(_) => (),
                        Err(_) => return,
                    }
                }
            });
        }

        recv
    }

    fn collect_thread_counts(&self, counts: &mut Vec<ThreadCount>) {
        counts.push(self.thread_count);
        self.pipeline.collect_thread_counts(counts);
    }

    fn buffer_size(mut self, size: usize) -> Self {
        self.channel_cap = size;
        self
    }
}

/// A pipeline stage that sequentially maps batches of items.
pub struct BatchSeqMap<P, F> {
    pipeline: P,
    f: F,
    batch_size: usize,
    channel_cap: usize,
}

impl<'scope, T, P: Pipelined<'scope>, F: FnMut(Vec<P::Output>) -> Vec<T>> Pipelined<'scope> for BatchSeqMap<P, F>
where
    F: Send + 'scope,
    T: Send + 'scope,
    P::Output: Send + 'scope,
{
    type Output = T;
    type Ordering = P::Ordering;

    fn spawn(mut self, scope: &Scope<'scope>, thread_counts: &[usize]) -> IndexedReceiver<Self::Output> {
        let inner = self.pipeline.spawn(scope, &thread_counts[1..]);
        let (send, recv) = bounded(self.channel_cap);
        scope.spawn(move |_| {
            let mut batch = Vec::new();
            let mut batch_indices = Vec::new();
            while let Ok((index, item)) = inner.recv() {
                batch_indices.push(index);
                batch.push(item);

                if batch.len() >= self.batch_size {
                    let mut taken = Vec::new();
                    std::mem::swap(&mut taken, &mut batch);
                    let items = (self.f)(taken);
                    assert_eq!(
                        items.len(),
                        self.batch_size,
                        "batch_seq_map: number of items returned from map function must equal batch size"
                    );
                    for (&index, item) in batch_indices.iter().zip(items) {
                        match send.send((index, item)) {
                            Ok(_) => (),
                            Err(_) => return,
                        }
                    }

                    batch_indices.clear();
                }
            }

            if !batch.is_empty() {
                let items = (self.f)(batch);
                assert_eq!(
                    items.len(),
                    batch_indices.len(),
                    "batch_seq_map: number of items returned from map function must equal batch size"
                );
                for (index, item) in batch_indices.into_iter().zip(items) {
                    match send.send((index, item)) {
                        Ok(_) => (),
                        Err(_) => return,
                    }
                }
            }
        });

        recv
    }

    fn collect_thread_counts(&self, counts: &mut Vec<ThreadCount>) {
        counts.push(ThreadCount::Fixed(1));
        self.pipeline.collect_thread_counts(counts);
    }

    fn buffer_size(mut self, size: usize) -> Self {
        self.channel_cap = size;
        self
    }
}

/// A pipeline stage that reorders the items to their original source order.
pub struct Reorder<P> {
    pipeline: P,
    channel_cap: usize,
}

impl<'scope, P: Pipelined<'scope>> Pipelined<'scope> for Reorder<P>
where
    P::Output: Send + 'scope,
{
    type Output = P::Output;
    type Ordering = Ordered;

    fn spawn(self, scope: &Scope<'scope>, thread_counts: &[usize]) -> IndexedReceiver<Self::Output> {
        let inner = self.pipeline.spawn(scope, &thread_counts[1..]);
        let (send, recv) = unbounded();

        scope.spawn(move |_| {
            let mut buffer = BTreeMap::new();
            let mut ordered_index = 0;

            while let Ok((unordered_index, item)) = inner.recv() {
                // Happy path: if the items we receive are already ordered,
                // we do not need to store them in the buffer at all.
                if unordered_index == ordered_index {
                    match send.send((ordered_index, item)) {
                        Ok(_) => (),
                        Err(_) => return,
                    }

                    ordered_index += 1;
                } else {
                    buffer.insert(unordered_index, item);
                }

                while let Some(item) = buffer.remove(&ordered_index) {
                    match send.send((ordered_index, item)) {
                        Ok(_) => (),
                        Err(_) => return,
                    }

                    ordered_index += 1;
                }
            }
        });

        recv
    }

    fn collect_thread_counts(&self, counts: &mut Vec<ThreadCount>) {
        counts.push(ThreadCount::Fixed(1));
        self.pipeline.collect_thread_counts(counts);
    }

    fn buffer_size(mut self, size: usize) -> Self {
        self.channel_cap = size;
        self
    }
}

#[cfg(test)]
mod tests {
    use crate::{IntoPipeline, Pipelined, ThreadCount};

    #[test]
    fn simple() {
        rayon::scope(|scope| {
            let pipeline = (0..100)
                .pipeline()
                .seq_map(|x| x * 2)
                .buffer_size(4)
                .into_iter(scope)
                .collect::<Vec<_>>();

            assert_eq!(pipeline, (0..100).map(|x| x * 2).collect::<Vec<_>>());
        });
    }

    #[test]
    fn chain() {
        rayon::scope(|scope| {
            let pipeline = (0..100)
                .pipeline()
                .seq_map(|x| x * 2)
                .buffer_size(4)
                .par_map(ThreadCount::Fixed(4), |x| x + 5)
                .reorder()
                .into_iter(scope)
                .collect::<Vec<_>>();

            assert_eq!(pipeline, (0..100).map(|x| (x * 2) + 5).collect::<Vec<_>>());
        });
    }
}
