DIRS=(
    output/msd_task06+icl+no_agent+long_horizon+no_augment
    output/msd_task05+no_agent+long_horizon+no_augment
)

for DIR in "${DIRS[@]}"; do
    echo "Removing directory: $DIR"
    rm -r "$DIR"
done