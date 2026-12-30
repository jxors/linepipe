# Linepipe
Linepipe provides a DSL for pipelining data processing over multiple threads.
It gives explicit control over paralellism and batching for each stage.

## Example

```rust
use linepipe::*;
let mut k = 0;
scope(|scope| {
    items.pipeline()
        // Sequential map that allows mutating k
        .seq_map(|x| {
            let a;
            (a, k) = foo(x, k);
            a
        })

        // Parallel bar running on all remaining threads.
        .par_map(ThreadCount::Fill(1), |x| bar(x))

        // Sequentially run baz on batches of up to 8 items at a time.
        .batch_seq_map(8, batch_baz)

        // Re-order buffer so that items appear in the original order.
        .reorder()
        .into_iter(scope)
        .collect::<Vec<_>>()
});
```

# License
[MPL-2.0](./LICENSE).