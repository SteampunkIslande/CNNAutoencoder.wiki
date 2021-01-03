Have you ever build a Pytorch model, found this very similar architecture around in github, and realized that the pretrained serialized model didn't match your architecture ?

Well, fear not, for I came across this nice solution while playing around with this AutoEncoder.

With this tutorial, I will take you through all the steps from creating your own module to running it using pre-trained weights from another compatible serialized module.

# Step one: Build your module

If you already know pytorch, you can skip to next step

Otherwise, you can use the UNet module definition found on this repository.
For the rest of this tutorial, I will assume that you already know what a module is.

# Step two: Try to load_state_dict on your module from serialized module with similar architecture

First, it is important to understand what serialization really is. Pytorch provides pickle-based data serialization, which makes saving and loading your module's state really easily.

Basically, serialization is the operation of writing any instance that supports serialization into a binary file that you can load later on into an instance with the exact same properties. This is called deserialiation.

So, back to your module, let's try to load your model's state_dict using a file that contains weights and biases from another module.

Below is some sample code (with UNet and a file you can find [here](https://drive.google.com/file/d/1qVYtDEObRAox8SDH4Tbqs2s117v7tFWG/view)):

```python
ae = UNet()
ae.load_state_dict(torch.load("some/path/to/a/saved/model.pth",map_location=lambda storage, loc: storage))
ae.eval()
```
Of course, you can replace UNet with any torch.nn.module you wish to load the trained weights to.

And this is where it could fail. If your model's layers have the exact same name as the pre-trained model ones, it will work just fine.
However, if for some reason you had slightly different architecture, the function will fail.

Here is an example with my code:
![load_state_dict : keys don't match](https://lh3.google.com/u/0/d/1FA6VWHxNLqGZ8Vuq-Aq16NrDqOztDi9y=w1920-h966-iv1)


