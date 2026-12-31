"""Versioned, bounded global-batch recovery for missing UE depth objects.

Dataset membership and sample seeds stay fixed. A missing object discards the
entire global batch before forward; it never substitutes a neighbouring frame.
"""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


def recovery_policy():
    return {
        'version': 'ue_missing_depth_global_skip_v1',
        'max_consecutive_missing_batches': 8,
        'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def missing_ue_depth_key(error):
    if error is None:
        return None
    message = str(error)
    if not all(text in message for text in (
        'Failed to build a UE manifest sample',
        'Disabled UE scene=',
        'errno=2(No such file or directory)',
    )):
        return None
    match = re.search(
        r'failed to stat \[key=(/aigc-3dv/uedata_360/\d+/\d+/Depth/\d+\.Depth\.png)\]',
        message,
    )
    return match.group(1) if match else None


def next_recoverable_batch(trainer, use_t2v=False):
    import torch
    import torch.distributed as dist

    policy = dict(trainer.config.data_error_recovery)
    if policy != recovery_policy():
        raise ValueError('Data recovery implementation/policy differs from launch snapshot')
    iterator = trainer.t2v_dataloader if use_t2v else trainer.dataloader
    if iterator is None:
        raise RuntimeError('Requested data stream is not configured')
    limit = policy['max_consecutive_missing_batches']
    distributed = dist.is_initialized()

    def totals(values):
        flags = torch.tensor(values, dtype=torch.int32, device=trainer.device)
        if distributed:
            dist.all_reduce(flags, op=dist.ReduceOp.SUM)
        return flags.tolist()

    def cursor():
        return dict(epoch=iterator.epoch, batch_index=iterator.batch_index,
                    batches_per_epoch=iterator.batches_per_epoch)

    for attempt in range(1, limit + 1):
        before = cursor()
        batch, error = None, None
        try:
            batch = next(iterator)
        except Exception as exc:
            error = exc
        after = cursor()
        missing_key = None if use_t2v else missing_ue_depth_key(error)
        advanced = (after['epoch'] * after['batches_per_epoch'] + after['batch_index']
                    - before['epoch'] * before['batches_per_epoch'] - before['batch_index'])
        fatal = (error is not None and missing_key is None) or advanced != 1
        failed, fatal_count = totals([int(error is not None), int(fatal)])
        if fatal_count:
            # Do not print SDK exception strings: they may contain credentials.
            raise RuntimeError(
                f'Unrecoverable data error on {fatal_count} rank(s); '
                'only confirmed missing UE depth objects may be skipped'
            ) from error
        if not failed:
            return batch

        record = dict(
            time=datetime.now(timezone.utc).isoformat(), policy=policy,
            step=trainer.step, rank=trainer.rank, world_size=trainer.world_size,
            stream='t2v' if use_t2v else 'video', consecutive_missing_batches=attempt,
            failed_ranks=failed, missing_key=missing_key,
            local_missing=missing_key is not None, before=before, after=after,
            action='stop_at_limit' if attempt == limit else 'discard_global_batch',
            forward_performed=False, optimizer_update_performed=False,
        )
        audit_error = None
        try:
            path = Path(trainer.output_path) / f'data_recovery_rank{trainer.rank:05d}.jsonl'
            with path.open('a') as handle:
                handle.write(json.dumps(record, sort_keys=True) + '\n')
                handle.flush()
        except Exception as exc:
            audit_error = exc
        if totals([int(audit_error is not None)])[0]:
            raise RuntimeError('Unable to persist data recovery audit; stopping all ranks') from audit_error
        trainer.main_print(
            f'[data recovery step={trainer.step}] missing UE depth on {failed}/'
            f'{trainer.world_size} ranks; discarding entire global batch '
            f'({attempt}/{limit}); no forward or optimizer update'
        )
        if attempt == limit:
            raise RuntimeError(f'{limit} consecutive missing UE depth batches; recovery limit reached') from error

        reset_error = None
        try:
            # Recreate every rank's workers at the next consumed logical cursor.
            # This also restores the immutable UE pool after its local disable.
            iterator.reset_workers()
        except Exception as exc:
            reset_error = exc
        if totals([int(reset_error is not None)])[0]:
            raise RuntimeError('DataLoader recovery failed; stopping all ranks') from reset_error

    raise AssertionError('unreachable')
