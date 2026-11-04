from Dataset.data_manager import SupplyScopeData
from Dataset.result_resolver import SupplyScopeResultResolver


data = SupplyScopeData()
data.load_all()
data.clean_all()

resolver = SupplyScopeResultResolver(data)

result = {
    "type": "table",
    "operation": "group_by",
    "data": __import__("pandas").DataFrame({
        "Region_ID": ["R005"],
        "Total": [4914066]
    })
}

resolved = resolver.resolve_ids(result)

print("\nResolved result:")
print(resolved["data"])