
def cross_entropy(logits, targets):

    log_sum_exp = logits.logsumexp(axis=1)

    correct_class_logits = (
        logits * targets
    ).sum(axis=1)

    loss = (
        log_sum_exp - correct_class_logits
    ).mean()

    return loss
