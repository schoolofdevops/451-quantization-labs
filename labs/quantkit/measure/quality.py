"""Task quality of an ONNX classifier: overall accuracy, accuracy by class, and the confusion matrix."""

import numpy as np
import onnxruntime as ort

BATCH = 500


def predict_labels(path, images, threads=1, provider="CPUExecutionProvider"):
    """Predicted class for each uint8 image [n, 1, 28, 28]: pixel / 255, batches of 500, argmax of the output."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), options, providers=[provider])
    name = session.get_inputs()[0].name
    out = []
    for i in range(0, len(images), BATCH):
        batch = images[i:i + BATCH].astype(np.float32) / np.float32(255)
        out.append(session.run(None, {name: batch})[0].argmax(axis=1))
    return np.concatenate(out)


def class_report(predicted, labels, classes):
    """(overall accuracy, [accuracy of each class], confusion[true][predicted])."""
    labels = np.asarray(labels).astype(int)
    predicted = np.asarray(predicted).astype(int)
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(confusion, (labels, predicted), 1)
    per_class = [float(confusion[c, c] / confusion[c].sum()) if confusion[c].sum() else float("nan")
                 for c in range(len(classes))]
    return float((predicted == labels).mean()), per_class, confusion


def macro_f1(labels, predicted, classes=(0, 1)):
    """Mean over the classes of 2 tp / (2 tp + fp + fn); a class with no true positive scores 0."""
    labels, predicted = np.asarray(labels), np.asarray(predicted)
    scores = []
    for c in classes:
        tp = int(((predicted == c) & (labels == c)).sum())
        fp = int(((predicted == c) & (labels != c)).sum())
        fn = int(((predicted != c) & (labels == c)).sum())
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(scores))


def predict_positive(path, tokenizer, texts, threads=1, provider="CPUExecutionProvider"):
    """Probability of class 1 for each sentence: softmax of the two logits, one sentence at a time."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=[provider])
    names = [i.name for i in session.get_inputs()]
    if "input_ids" not in names:
        raise ValueError(f"no input named input_ids (inputs: {', '.join(names)})")
    out = []
    for text in texts:
        ids = np.array([tokenizer.encode(text).ids], dtype=np.int64)
        feed = {"input_ids": ids}
        if "attention_mask" in names:
            feed["attention_mask"] = np.ones_like(ids)
        if "token_type_ids" in names:
            feed["token_type_ids"] = np.zeros_like(ids)
        logits = session.run(None, feed)[0][0].astype(np.float64)
        e = np.exp(logits - logits.max())
        out.append(float(e[1] / e.sum()))
    return np.array(out)


def first_wrong_class(baseline, candidate, images, labels, classes, threads=1):
    """The failure example of an ONNX classifier: the first test image the candidate gets wrong and the baseline gets
    right, as a `failure_example` block with reason `wrong-class`. None when there is no such image."""
    base = predict_labels(baseline, images, threads)
    cand = predict_labels(candidate, images, threads)
    for i in range(len(labels)):
        if int(cand[i]) != int(labels[i]) and int(base[i]) == int(labels[i]):
            truth, got = classes[int(labels[i])], classes[int(cand[i])]
            return {"input": f"test image {i}, label {truth}", "baseline_output": classes[int(base[i])],
                    "candidate_output": got, "reason": "wrong-class",
                    "why_it_matters": f"the release would call this {truth} a {got}"}
    return None
