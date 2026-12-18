# The WebAssembly build has a module with threads for isolated pages, of 1 GB, with a Worker per logical processor

## Context

Threads in WebAssembly are Workers that share the module's memory, which a browser gives only to a page that is
cross-origin isolated, and a page that embeds content of other origins cannot always be isolated. A Worker starts only
once the code that asked for it returns to the browser, and ggml starts its threads for each graph and waits for them
within the same call. A shared memory declares the most it may grow to when it is made, and Safari on iOS counts that
most against the process at once: it refused a shared memory of 2 GB on iOS 16.2, where 1 GB was made.

## Decision

- **Two modules**: one on one thread, for any page, and one with threads, for a page that is cross-origin isolated.
- **The module with threads starts a Worker for each of the browser's logical processors before it runs**, and the
  library refuses more threads than that when they are set.
- **It computes on 4 threads by default**, or on the logical processors where they are fewer.
- **Its memory grows to 1 GB at most**, and the module without threads to 4 GB.

The alternatives were turned down:

- One module, with threads. A page that cannot be cross-origin isolated could not run speech.cpp at all.
- Starting a Worker when a thread is asked for. ggml waits for its threads inside the call that started them, and the
  Worker would start only after that call returned: the call would never end.
- The machine's logical processors by default. A browser does not tell performance cores from the others, and with all
  of them the first request was several times slower than with 4.
- A shared memory of 2 GB or 4 GB, which Safari on iOS refuses as the module starts.

## Consequences

A page that runs the module with threads serves its own files with the headers of cross-origin isolation, and fetches a
model from another origin only where that origin allows it. A model larger than about 1 GB, with its requests, runs
only in the module without threads.
