# Datasets go here (they are NOT in the git repository)

Both datasets are restricted to BITS accounts, and the fraud file contains personal data, so they are
excluded via `.gitignore`. Download them yourself **while logged in to Google with your BITS e-mail**:

| Save the file in this folder as | Download link | Typical downloaded name |
|---|---|---|
| `fraud_dataset.csv` | https://drive.google.com/file/d/1BxeUHfHk9OH9fEFmenW78b5BPR2aJKia/view | `fraudDataset.csv` (≈ 87 MB) |
| `inventory_dataset.csv` | https://drive.google.com/file/d/1L2fjBAYANi2ctrNW5ScCB5eARNBT8Hwm/view | `InventoryDataset.csv` (≈ 49 KB) |

The names must match **exactly**, in lower case: `fraud_dataset.csv` and `inventory_dataset.csv`.

Quick check (macOS / Linux, from the project root):

```bash
ls -l data/fraud_dataset.csv data/inventory_dataset.csv
head -1 data/fraud_dataset.csv      # must contain: category, amt, is_fraud
head -1 data/inventory_dataset.csv  # must contain: ProductName, OrderItemQuantity, ProductStandardCost, OrderDate
```
