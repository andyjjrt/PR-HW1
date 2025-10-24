from PR.train import Trainer

def main():
    trainer = Trainer("/home/andyjjrt/codes/PR-HW1/iris.csv")
    trainer.train(80)
    trainer.eval()


if __name__ == "__main__":
    main()
