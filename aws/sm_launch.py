#!/usr/bin/env python3
"""Drive the SmolVLA/LIBERO SageMaker jobs from the Mac. See AWS-SAGEMAKER.md.

Run with the local tooling venv:  .venv-aws/bin/python aws/sm_launch.py <command>

Commands:
    bootstrap   create the S3 bucket, the execution role and the $25 budget alert
    upload      sync remote/*.py to s3://<bucket>/code/
    launch      create a training job for one phase
    status      one-line status of a job (or every job of this project)
    logs        tail CloudWatch logs for a job
    fetch       download a finished job's output to results/
    cooldown    release a warm pool (KeepAlivePeriodInSeconds=0)
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

PROFILE = os.environ.get("AWS_PROFILE", "default")
REGION = "us-east-1"
ACCOUNT = os.environ.get("AWS_ACCOUNT_ID") or boto3.Session(
    profile_name=PROFILE, region_name=REGION).client("sts").get_caller_identity()["Account"]
BUCKET = f"smolvla-libero-{ACCOUNT}"
ROLE_NAME = "smolvla-sagemaker-role"
ROLE_ARN = f"arn:aws:iam::{ACCOUNT}:role/{ROLE_NAME}"
IMAGE = ("763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:"
         "2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker-v2.8")
PROJECT = Path(__file__).resolve().parent.parent

PRICE_PER_HOUR = {"ml.g6e.2xlarge": 2.80, "ml.g5.2xlarge": 1.515}

session = boto3.Session(profile_name=PROFILE, region_name=REGION)
sm = session.client("sagemaker")
s3 = session.client("s3")
logs = session.client("logs")


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


# ----------------------------------------------------------------- bootstrap


def bootstrap(args):
    iam = session.client("iam")
    budgets = session.client("budgets")

    # 1. Bucket: private, encrypted, versioning off (checkpoints are large and churn).
    try:
        s3.head_bucket(Bucket=BUCKET)
        print(f"bucket s3://{BUCKET} already exists")
    except ClientError:
        s3.create_bucket(Bucket=BUCKET)  # us-east-1 takes no LocationConstraint
        s3.put_public_access_block(
            Bucket=BUCKET,
            PublicAccessBlockConfiguration={"BlockPublicAcls": True, "IgnorePublicAcls": True,
                                            "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
        s3.put_bucket_encryption(
            Bucket=BUCKET,
            ServerSideEncryptionConfiguration={"Rules": [
                {"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]})
        print(f"created bucket s3://{BUCKET} (private, AES256)")

    # 2. Execution role: SageMaker full access + this bucket only.
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"},
        "Action": "sts:AssumeRole"}]}
    try:
        iam.get_role(RoleName=ROLE_NAME)
        print(f"role {ROLE_NAME} already exists")
    except ClientError:
        iam.create_role(RoleName=ROLE_NAME, AssumeRolePolicyDocument=json.dumps(trust),
                        Description="SmolVLA/LIBERO project - SageMaker training jobs")
        print(f"created role {ROLE_NAME}")
    iam.attach_role_policy(RoleName=ROLE_NAME,
                           PolicyArn="arn:aws:iam::aws:policy/AmazonSageMakerFullAccess")
    iam.put_role_policy(RoleName=ROLE_NAME, PolicyName="smolvla-bucket-access",
                        PolicyDocument=json.dumps({"Version": "2012-10-17", "Statement": [{
                            "Effect": "Allow",
                            "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject",
                                       "s3:ListBucket", "s3:GetBucketLocation"],
                            "Resource": [f"arn:aws:s3:::{BUCKET}", f"arn:aws:s3:::{BUCKET}/*"]}]}))
    print("attached AmazonSageMakerFullAccess + inline bucket policy")

    # 3. Cost alert at $25.
    if args.email:
        try:
            budgets.create_budget(
                AccountId=ACCOUNT,
                Budget={"BudgetName": "smolvla-libero-25usd", "BudgetLimit": {"Amount": "25",
                        "Unit": "USD"}, "TimeUnit": "MONTHLY", "BudgetType": "COST"},
                NotificationsWithSubscribers=[{
                    "Notification": {"NotificationType": "ACTUAL", "ComparisonOperator": "GREATER_THAN",
                                     "Threshold": 80.0, "ThresholdType": "PERCENTAGE"},
                    "Subscribers": [{"SubscriptionType": "EMAIL", "Address": args.email}]}])
            print(f"created $25 budget alert -> {args.email}")
        except ClientError as e:
            print(f"budget alert not created: {e}")
    else:
        print("no --email given; skipping the budget alert")


def upload(args):
    """Sync the helper scripts to the code channel. aws-cli is simpler than paginating boto3."""
    cmd = ["aws", "s3", "sync", str(PROJECT / "remote"), f"s3://{BUCKET}/code/",
           "--exclude", "*", "--include", "*.py", "--delete",
           "--profile", PROFILE, "--region", REGION]
    print("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


# -------------------------------------------------------------------- launch


PHASE_DEFAULTS = {
    #  phase    : (instance,          max_runtime_s, keepalive_s)
    "smoke":      ("ml.g5.2xlarge",   3600,          0),
    "calib":      ("ml.g6e.2xlarge",  3600,          1200),
    "train":      ("ml.g6e.2xlarge",  13200,         0),
    # install + dataset download + calibration + 2.5 h training + final eval
    "calibtrain": ("ml.g6e.2xlarge",  12600,         0),   # 3.5 h hard cap
    "evalpub":    ("ml.g5.2xlarge",   16200,         0),
    "evalmodel":  ("ml.g5.2xlarge",   18000,         0),
    "probe":      ("ml.g5.2xlarge",   7200,          0),
}


def launch(args):
    instance, max_runtime, keepalive = PHASE_DEFAULTS[args.phase]
    if args.instance:
        instance = args.instance
    if args.max_runtime:
        max_runtime = args.max_runtime
    if args.keepalive is not None:
        keepalive = args.keepalive

    job = args.job_name or f"smolvla-{args.phase}-{stamp()}"
    container_args = ["--phase", args.phase]
    for flag, value in (("--run-name", args.run_name), ("--steps", args.steps),
                        ("--save-freq", args.save_freq), ("--batch-size", args.batch_size),
                        ("--calib-steps", args.calib_steps), ("--n-episodes", args.n_episodes),
                        ("--budget-hours", args.budget_hours),
                        ("--publish-uri", f"s3://{BUCKET}/output"),
                        ("--batch-size-eval", args.batch_size_eval)):
        if value is not None:
            container_args += [flag, str(value)]
    # Single token: the value itself starts with "--", which a separate argument would hide.
    if args.train_extra:
        container_args.append(f"--train-extra={args.train_extra}")
    for flag, value in (("--policy", args.policy), ("--seeds", args.seeds),
                        ("--nas-list", args.nas_list), ("--label", args.label),
                        ("--probe-checkpoints", args.probe_checkpoints),
                        ("--probe-frames", args.probe_frames),
                        ("--probe-seed", args.probe_seed)):
        if value:
            container_args += [flag, str(value)]

    resource = {"InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": args.volume_gb}
    if keepalive:
        resource["KeepAlivePeriodInSeconds"] = min(keepalive, 3600)

    request = {
        "TrainingJobName": job,
        "RoleArn": ROLE_ARN,
        "AlgorithmSpecification": {
            "TrainingImage": IMAGE,
            "TrainingInputMode": "File",
            "ContainerEntrypoint": ["python", "/opt/ml/input/data/code/sm_entry.py"],
            "ContainerArguments": container_args,
        },
        "InputDataConfig": [{
            "ChannelName": "code",
            "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix", "S3Uri": f"s3://{BUCKET}/code/",
                "S3DataDistributionType": "FullyReplicated"}},
        }],
        "OutputDataConfig": {"S3OutputPath": f"s3://{BUCKET}/output/"},
        "ResourceConfig": resource,
        "StoppingCondition": {"MaxRuntimeInSeconds": max_runtime},
        "CheckpointConfig": {"S3Uri": f"s3://{BUCKET}/checkpoints/{args.run_name or args.phase}/",
                             "LocalPath": "/opt/ml/checkpoints"},
        "Environment": {"PYTHONUNBUFFERED": "1"},
        "Tags": [{"Key": "Project", "Value": "smolvla-libero"}],
    }

    est = max_runtime / 3600 * PRICE_PER_HOUR.get(instance, 0)
    print(json.dumps(request, indent=2))
    print(f"\n{instance} @ ${PRICE_PER_HOUR.get(instance, 0)}/h, "
          f"max {max_runtime / 3600:.1f} h -> worst case ${est:.2f}")
    if args.dry_run:
        print("DRY RUN: not submitted")
        return
    sm.create_training_job(**request)
    print(f"launched {job}")


# ------------------------------------------------------------ status / logs


def describe(job):
    d = sm.describe_training_job(TrainingJobName=job)
    inst = d["ResourceConfig"]["InstanceType"]
    billed = d.get("BillableTimeInSeconds")
    cost = (billed or 0) / 3600 * PRICE_PER_HOUR.get(inst, 0)
    return {
        "job": job, "status": d["TrainingJobStatus"],
        "secondary": d.get("SecondaryStatus"), "instance": inst,
        "billable_s": billed, "cost_usd": round(cost, 2),
        "failure": d.get("FailureReason"),
    }


def status(args):
    if args.job:
        jobs = [args.job]
    else:
        jobs = [j["TrainingJobName"] for j in sm.list_training_jobs(
            NameContains="smolvla", MaxResults=20, SortBy="CreationTime",
            SortOrder="Descending")["TrainingJobSummaries"]]
    total = 0.0
    for j in jobs:
        d = describe(j)
        total += d["cost_usd"]
        line = (f"{d['job']:<40} {d['status']:<10} {d['secondary'] or '':<22} "
                f"{d['instance']:<17} billed={d['billable_s'] or '-':<7} ${d['cost_usd']:.2f}")
        print(line)
        if d["failure"]:
            print(f"    FAILURE: {d['failure'][:400]}")
    print(f"{'TOTAL':<40} ${total:.2f}")


def tail_logs(args):
    group = "/aws/sagemaker/TrainingJobs"
    try:
        streams = logs.describe_log_streams(logGroupName=group, logStreamNamePrefix=args.job,
                                            orderBy="LogStreamName", limit=5)["logStreams"]
    except ClientError as e:
        print(f"no logs yet: {e}")
        return
    if not streams:
        print("no log streams yet (container still starting)")
        return
    for st in streams:
        print(f"--- {st['logStreamName']} ---")
        events = logs.get_log_events(logGroupName=group, logStreamName=st["logStreamName"],
                                     limit=args.lines, startFromHead=False)["events"]
        for e in events:
            print(e["message"].rstrip())


def fetch(args):
    dest = PROJECT / "results" / args.job
    dest.mkdir(parents=True, exist_ok=True)
    for sub in ("output", "model"):
        cmd = ["aws", "s3", "cp", f"s3://{BUCKET}/output/{args.job}/{sub}.tar.gz",
               str(dest / f"{sub}.tar.gz"), "--profile", PROFILE, "--region", REGION]
        print("+ " + " ".join(cmd))
        subprocess.run(cmd, check=False)
    print(f"downloaded to {dest} (untar with: tar xzf {dest}/output.tar.gz -C {dest})")


def cooldown(args):
    sm.update_training_job(TrainingJobName=args.job,
                           ResourceConfig={"KeepAlivePeriodInSeconds": 0})
    print(f"released warm pool for {args.job}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bootstrap"); b.add_argument("--email"); b.set_defaults(fn=bootstrap)
    sub.add_parser("upload").set_defaults(fn=upload)

    l = sub.add_parser("launch")
    l.add_argument("--phase", required=True, choices=sorted(PHASE_DEFAULTS))
    l.add_argument("--job-name"); l.add_argument("--instance")
    l.add_argument("--run-name"); l.add_argument("--steps", type=int)
    l.add_argument("--save-freq", type=int); l.add_argument("--batch-size", type=int)
    l.add_argument("--calib-steps", type=int); l.add_argument("--n-episodes", type=int)
    l.add_argument("--budget-hours", type=float)
    l.add_argument("--train-extra", default="")
    l.add_argument("--policy", default=""); l.add_argument("--seeds", default="")
    l.add_argument("--nas-list", default=""); l.add_argument("--label", default="")
    l.add_argument("--probe-checkpoints", default="")
    l.add_argument("--probe-frames", default=""); l.add_argument("--probe-seed", default="")
    l.add_argument("--batch-size-eval", type=int)
    l.add_argument("--max-runtime", type=int); l.add_argument("--keepalive", type=int)
    l.add_argument("--volume-gb", type=int, default=200)
    l.add_argument("--dry-run", action="store_true")
    l.set_defaults(fn=launch)

    s = sub.add_parser("status"); s.add_argument("--job"); s.set_defaults(fn=status)
    g = sub.add_parser("logs"); g.add_argument("--job", required=True)
    g.add_argument("--lines", type=int, default=40); g.set_defaults(fn=tail_logs)
    f = sub.add_parser("fetch"); f.add_argument("--job", required=True); f.set_defaults(fn=fetch)
    c = sub.add_parser("cooldown"); c.add_argument("--job", required=True); c.set_defaults(fn=cooldown)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
