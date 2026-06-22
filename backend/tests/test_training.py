from src.training.trainer import Trainer

def test_training():
    print("[TEST] Training start...")
    trainer = Trainer()
    trainer.train()
    print("[TEST PASSED] Training ran")

if __name__ == "__main__":
    test_training()