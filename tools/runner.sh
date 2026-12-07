#!/bin/bash

TARGET=$1
CORPUS=$2
PUSH_ON_CRASH=$3
OPTS=$4

while true; do
    # commands to run repeatedly
    curl $PUSH_ON_CRASH -d "Fuzzer Restarted"
    fuzzer-tool fuzz $TARGET -d $CORPUS  --push-on-crash $PUSH_ON_CRASH $OPTS
    sleep 1
done
