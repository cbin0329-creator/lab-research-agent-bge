from app.agent import classify_task

def test_classify_metric():
    assert classify_task("检查 mAP50 在全文出现的位置") == "metric_check"

def test_classify_paper():
    assert classify_task("这篇论文的模型是什么？") == "paper_qa"
