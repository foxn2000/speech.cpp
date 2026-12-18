# speech serve holds a model of each task, and replaces one only after its requests end

## Context

A page or a program that both speaks and transcribes needs a model of each task, and a transcription by the regions
where someone speaks needs a detection model beside the recognizer
([the record of transcription by regions](transcription-by-regions-recognizes-each-region-where-someone-speaks-alone-in-the-tools-and-joins-the-texts.md)).
The page of `speech serve --open`
([the page's record](speech-serve-has-a-page-guarded-by-a-loopback-host-and-the-origin.md)) lets a user pick models of
the catalog and switch between them without restarting the server. A model takes up to gigabytes of memory, and the
machines speech.cpp runs on include laptops with 8 GB.

## Decision

- **The server holds at most one model of each task**: synthesis, recognition, detection, diarization, enhancement and
  dialogue. Each endpoint uses the model of its task, and a request whose task has no model is refused with a message
  that says which model to give. The detection model, which no endpoint takes alone, is given like the others.
- **The page replaces the model of a task by a model of the catalog, and two models of a task never take memory
  together.** While the new file is fetched, the model held keeps serving; then the server lets it go, waits until the
  last request on it has ended, and only then loads the new one. Meanwhile the endpoints of that task answer a 503
  `model_loading` with `Retry-After`. A load that fails leaves the task without a model, and says why.
- **Each request keeps the models it runs on until it has ended**, and each model runs its requests one at a time in
  the order they arrive, in a queue of its own, so that a transcription does not wait for a speech. A client that goes
  away cancels its request, so that the next one is not held up.

The alternatives were turned down:

- Loading the new model before letting the old one go, so that requests never wait. It needs memory for both, which a
  laptop running a 2 GB model does not have.
- Cancelling the old model's requests at once. A speech the user is listening to would break off; the page stops its own
  requests before it replaces a model.
- Any number of models per task, chosen by the request's `model`. The memory of each would stay taken until the server
  ends, and nothing would decide which to let go.

## Consequences

A client that names the model in a request names the one of its task; one that leaves it out gets the model held. A
program that starts `speech serve` with a model of each task gets every endpoint from one process.
