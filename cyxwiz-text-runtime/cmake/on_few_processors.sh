#!/bin/sh
# Runs a command on a few of the processors this process may use:
#   on_few_processors.sh <how many> <command> <arguments...>
# All that the command starts is held to the same ones, whatever number of jobs it believes it may run.
# Where that cannot be done, the command is not run.
count=$1
shift
if ! command -v taskset > /dev/null 2>&1; then
    echo "Not run: this system has no taskset, which holds it to a few processors" >&2
    exit 1
fi
# "pid 123's current affinity list: 0-3,8"
allowed=$(taskset -cp $$ | sed 's/.*: *//')
few=""
taken=0
for range in $(echo "$allowed" | tr ',' ' '); do
    range=${range%%:*}
    processor=${range%-*}
    last=${range#*-}
    while [ "$processor" -le "$last" ] && [ "$taken" -lt "$count" ]; do
        few="$few${few:+,}$processor"
        processor=$((processor + 1))
        taken=$((taken + 1))
    done
done
if [ -z "$few" ]; then
    echo "Not run: taskset does not tell which processors may be used" >&2
    exit 1
fi
echo "Held to $taken of the computer's processors ($few)"
exec taskset -c "$few" "$@"
