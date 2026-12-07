# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Tôi quan sát thấy mode `decision` chỉ tính loss trên 37/1.194 token (khoảng 3,1%), đúng phần gọi `assign_vehicle` cuối cùng và token dừng `<|im_end|>`.
Tôi giữ system prompt, yêu cầu người dùng, các quyết định trước và kết quả tool làm context, vì tool result là quan sát từ môi trường chứ không phải nội dung model phải tự sinh.
Khi thử mode `everything`, tôi thấy cả 1.194 token đều mang loss, bao gồm tool result; cách này có thể dạy model tự bịa observation nên tôi không dùng để train.
Tôi kiểm tra prompt inference là prefix của text training và phần được giám sát kết thúc đúng token dừng.
Với trajectory bốn quyết định này, tôi thấy render cả trajectory chỉ có lượt cuối khớp prefix inference (1/4), nên tôi dùng một dòng cho mỗi quyết định.
